"""The decomposition loop.

For each question:
  1. Retrieve the top-k paragraphs for the current query and add them to the context
  2. Ask the model if it can answer. If not, it writes one follow-up question
  3. The follow-up question becomes the next query
  4. On the last hop, the model has to answer from the context it has

To save requests, all questions go through hop 1 together, then the ones still open go
through hop 2, and so on. The result for each question is the same as running it alone.
Only the order of the API calls changes.

Batches are smaller here than in the single-call methods, because the follow-up
questions are what's being tested and other questions in the prompt could influence
them.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import llm, prompts, schemas
from .baseline import build_record
from .metrics import normalize_answer
from .retrieve import Retriever

MAX_HOPS = 3
REPEAT_JACCARD_THRESHOLD = 0.9


def _token_set(text: str) -> set[str]:
    return set(normalize_answer(text).split())


def is_repeat(candidate: str, previous: Sequence[str]) -> tuple[bool, str | None]:
    """Has almost the same follow-up question been asked before?

    An exact match after normalization catches repeats, and a high token overlap catches
    rewordings. Either means the loop is stuck, so the model is asked to answer.
    """
    norm_candidate = normalize_answer(candidate)
    if not norm_candidate:
        return True, "empty_subquestion"

    candidate_tokens = _token_set(candidate)
    for prior in previous:
        if normalize_answer(prior) == norm_candidate:
            return True, prior
        prior_tokens = _token_set(prior)
        union = candidate_tokens | prior_tokens
        if union and len(candidate_tokens & prior_tokens) / len(union) >= REPEAT_JACCARD_THRESHOLD:
            return True, prior
    return False, None


class _State:
    """What is known about one question as it goes through the hops."""

    __slots__ = (
        "example", "query", "accumulated", "seen_titles", "sub_questions",
        "hops_log", "status", "stop_reason", "pred_answer", "pred_sp",
        "parse_ok", "parse_error",
    )

    def __init__(self, example: dict[str, Any]):
        self.example = example
        self.query = example["question"]
        self.accumulated: list[dict[str, Any]] = []
        self.seen_titles: set[str] = set()
        self.sub_questions: list[str] = []
        self.hops_log: list[dict[str, Any]] = []
        self.status = "deciding"
        self.stop_reason = "hop_limit"
        self.pred_answer = ""
        self.pred_sp: list[tuple[str, int]] = []
        self.parse_ok = True
        self.parse_error: str | None = None


def run_iterative(
    examples: Sequence[dict[str, Any]],
    retriever: Retriever,
    k: int = 2,
    max_hops: int = MAX_HOPS,
    batch_size: int = 3,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run the loop over many questions, one hop at a time, in batches."""
    states = {ex["id"]: _State(ex) for ex in examples}
    total = len(examples)

    def retrieve_and_accumulate(state: _State, hop: int) -> dict[str, Any]:
        hits = retriever.retrieve(
            state.example, state.query, k=k, exclude_titles=state.seen_titles
        )
        new_titles = []
        for hit in hits:
            if hit["title"] in state.seen_titles:
                continue
            state.seen_titles.add(hit["title"])
            state.accumulated.append({"title": hit["title"], "sentences": hit["sentences"]})
            new_titles.append(hit["title"])
        return {
            "hop": hop,
            "query": state.query,
            "is_subquestion": hop > 1,
            "retrieved": [{"title": h["title"], "score": round(h["score"], 4)} for h in hits],
            "new_titles": new_titles,
            "n_accumulated": len(state.accumulated),
            "accumulated_titles": [p["title"] for p in state.accumulated],
        }

    # ------------------------------------------------------------ hop rounds
    for hop in range(1, max_hops + 1):
        active = [s for s in states.values() if s.status == "deciding"]
        if not active:
            break

        hop_entries = {s.example["id"]: retrieve_and_accumulate(s, hop) for s in active}

        if hop >= max_hops:
            # Last hop: everything still open has to be answered.
            for state in active:
                entry = hop_entries[state.example["id"]]
                entry["decision"] = "forced_answer_hop_limit"
                state.hops_log.append(entry)
                state.status = "needs_forced"
                state.stop_reason = "hop_limit"
            break

        items = [
            (
                state.example["id"],
                prompts.decide_block(
                    state.example["question"], state.accumulated, state.sub_questions
                ),
            )
            for state in active
        ]
        responses = llm.call_batch_json(
            items,
            system=prompts.DECIDE_SYSTEM,
            schema=schemas.DECIDE_SCHEMA,
            hop=hop,
            prompt_version=prompts.PROMPT_VERSION,
            max_batch=batch_size,
        )

        for state in active:
            qid = state.example["id"]
            entry = hop_entries[qid]
            response = responses.get(
                qid, {"data": None, "parse_ok": False, "parse_error": "no_response"}
            )

            if not response["parse_ok"]:
                # If the decision can't be parsed, don't count it as a wrong answer. Ask
                # for an answer with the context so far.
                entry["decision"] = "parse_failure"
                state.hops_log.append(entry)
                state.status = "needs_forced"
                state.stop_reason = "decide_parse_failure"
                state.parse_error = response["parse_error"]
                continue

            data = response["data"] or {}
            if bool(data.get("can_answer")):
                state.pred_answer = llm.coerce_answer(data.get("answer"))
                state.pred_sp = llm.coerce_supporting_sentences(data.get("supporting_sentences"))
                entry["decision"] = "can_answer"
                state.hops_log.append(entry)
                state.status = "done"
                state.stop_reason = "model_can_answer"
                continue

            next_question = llm.coerce_answer(data.get("next_question"))
            repeated, matched = is_repeat(next_question, [state.example["question"], *state.sub_questions])
            if repeated:
                entry["decision"] = "repeated_subquestion"
                entry["rejected_subquestion"] = next_question
                entry["repeat_of"] = matched
                state.hops_log.append(entry)
                state.status = "needs_forced"
                state.stop_reason = "repeated_subquestion"
                continue

            entry["decision"] = "next_question"
            entry["next_question"] = next_question
            state.hops_log.append(entry)
            state.sub_questions.append(next_question)
            state.query = next_question

        if on_progress:
            on_progress(sum(1 for s in states.values() if s.status != "deciding"), total)

    # --------------------------------------------------- forced-answer round
    forced = [s for s in states.values() if s.status == "needs_forced"]
    if forced:
        items = [
            (s.example["id"], prompts.answer_block(s.example["question"], s.accumulated))
            for s in forced
        ]
        responses = llm.call_batch_json(
            items,
            system=prompts.ANSWER_SYSTEM,
            schema=schemas.ANSWER_SCHEMA,
            hop=max_hops + 1,
            prompt_version=prompts.PROMPT_VERSION,
            max_batch=batch_size,
        )
        for state in forced:
            response = responses.get(
                state.example["id"],
                {"data": None, "parse_ok": False, "parse_error": "no_response"},
            )
            state.parse_ok = response["parse_ok"]
            if response["parse_ok"]:
                data = response["data"] or {}
                state.pred_answer = llm.coerce_answer(data.get("answer"))
                state.pred_sp = llm.coerce_supporting_sentences(data.get("supporting_sentences"))
            else:
                state.pred_answer, state.pred_sp = "", []
                state.parse_error = response["parse_error"]
            state.status = "done"

    if on_progress:
        on_progress(total, total)

    # ------------------------------------------------------------- assembly
    records = []
    for example in examples:
        state = states[example["id"]]
        records.append(
            build_record(
                example=example,
                method="iterative",
                pred_answer=state.pred_answer,
                pred_sp=state.pred_sp,
                context_paragraphs=state.accumulated,
                retrieved_titles=[p["title"] for p in state.accumulated],
                parse_ok=state.parse_ok,
                parse_error=state.parse_error,
                extra={
                    "n_hops": len(state.hops_log),
                    "stop_reason": state.stop_reason,
                    "sub_questions": state.sub_questions,
                    "hops": state.hops_log,
                    "n_unique_paragraphs_used": len(state.accumulated),
                    "n_subquestions": len(state.sub_questions),
                },
            )
        )
    return records
