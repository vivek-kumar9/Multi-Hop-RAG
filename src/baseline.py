"""Single-call methods.

Four conditions share one code path, differing only in which paragraphs reach
the prompt:

  nocontext  - no paragraphs (closed-book control)
  baseline   - top-2 by cosine similarity to the original question
  top6       - top-6 by cosine similarity (equal-context-budget control)
  gold       - the 2 gold paragraphs (upper bound)

top6 controls for context volume. Iterative accumulates up to 6 paragraphs
across 3 hops while the baseline sees 2, so top6 gives a single-shot retriever
the same paragraph budget and separates decomposition from context size.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from . import llm, prompts, schemas
from .dataset import gold_paragraphs, gold_titles
from .metrics import score_prediction
from .retrieve import Retriever, retrieval_recall

SINGLE_CALL_METHODS = ("nocontext", "baseline", "top6", "gold")

METHOD_K = {"baseline": 2, "top6": 6}


def validate_citations(
    predicted: Sequence[tuple[str, int]], available: Sequence[dict[str, Any]]
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Split predicted citations by whether they resolve against the shown context.

    Both halves are returned. Invalid citations are still scored as false
    positives, matching the official scorer; the count is kept separately as a
    format-compliance diagnostic.
    """
    resolvable = {
        (para["title"], i) for para in available for i in range(len(para["sentences"]))
    }
    valid = [c for c in predicted if c in resolvable]
    invalid = [c for c in predicted if c not in resolvable]
    return valid, invalid


def build_record(
    example: dict[str, Any],
    method: str,
    pred_answer: str,
    pred_sp: Sequence[tuple[str, int]],
    context_paragraphs: Sequence[dict[str, Any]],
    retrieved_titles: Sequence[str],
    parse_ok: bool,
    parse_error: str | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one scored per-question result record."""
    _, invalid = validate_citations(pred_sp, context_paragraphs)
    gold = gold_titles(example)

    record: dict[str, Any] = {
        "id": example["id"],
        "question": example["question"],
        "type": example["type"],
        "level": example["level"],
        "gold_answer": example["answer"],
        "gold_supporting_facts": [list(sf) for sf in example["supporting_facts"]],
        "gold_titles": gold,
        "method": method,
        "prompt_version": prompts.PROMPT_VERSION,
        "provider": llm.PROVIDER,
        "model": llm.MODEL,
        "pred_answer": pred_answer,
        "pred_supporting_facts": [list(sp) for sp in pred_sp],
        "parse_ok": parse_ok,
        "parse_error": parse_error,
        "n_invalid_citations": len(invalid),
        "invalid_citations": [list(c) for c in invalid],
        "retrieved_titles": list(retrieved_titles),
        "retrieval_recall": retrieval_recall(retrieved_titles, gold),
        "n_context_paragraphs": len(context_paragraphs),
        "n_candidate_paragraphs": len(example["paragraphs"]),
        "short_context": len(example["paragraphs"]) != 10,
    }
    record["metrics"] = score_prediction(
        pred_answer=pred_answer,
        pred_sp=pred_sp,
        gold_answer=example["answer"],
        gold_sp=example["supporting_facts"],
    )
    if extra:
        record.update(extra)
    return record


def select_paragraphs(
    example: dict[str, Any], retriever: Retriever | None, method: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Choose the context paragraphs for a single-call method. Returns (paragraphs, hop_log)."""
    if method == "nocontext":
        return [], [{"hop": 0, "query": "<no retrieval>", "retrieved": []}]

    if method == "gold":
        paragraphs = gold_paragraphs(example)
        return paragraphs, [
            {
                "hop": 1,
                "query": "<gold paragraphs, no retrieval>",
                "retrieved": [{"title": p["title"], "score": None} for p in paragraphs],
            }
        ]

    assert retriever is not None, f"method {method} requires a retriever"
    k = METHOD_K[method]
    hits = retriever.retrieve(example, example["question"], k=k)
    paragraphs = [{"title": h["title"], "sentences": h["sentences"]} for h in hits]
    return paragraphs, [
        {
            "hop": 1,
            "query": example["question"],
            "retrieved": [{"title": h["title"], "score": round(h["score"], 4)} for h in hits],
        }
    ]


def run_single_call_method(
    examples: Sequence[dict[str, Any]],
    retriever: Retriever | None,
    method: str,
    batch_size: int = 5,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run one of the single-call conditions over many questions, batched."""
    assert method in SINGLE_CALL_METHODS, f"unknown single-call method: {method}"

    contexts: dict[str, list[dict[str, Any]]] = {}
    hop_logs: dict[str, list[dict[str, Any]]] = {}
    items: list[tuple[str, str]] = []

    for example in examples:
        paragraphs, hop_log = select_paragraphs(example, retriever, method)
        contexts[example["id"]] = paragraphs
        hop_logs[example["id"]] = hop_log
        if method == "nocontext":
            items.append((example["id"], prompts.nocontext_block(example["question"])))
        else:
            items.append((example["id"], prompts.answer_block(example["question"], paragraphs)))

    system = prompts.NOCONTEXT_SYSTEM if method == "nocontext" else prompts.ANSWER_SYSTEM
    schema = schemas.NOCONTEXT_SCHEMA if method == "nocontext" else schemas.ANSWER_SCHEMA

    responses = llm.call_batch_json(
        items,
        system=system,
        schema=schema,
        hop=0,
        prompt_version=prompts.PROMPT_VERSION,
        max_batch=batch_size,
        on_progress=on_progress,
    )

    records = []
    for example in examples:
        response = responses.get(
            example["id"],
            {"data": None, "parse_ok": False, "parse_error": "no_response", "cached": False},
        )
        data = response.get("data") or {}
        if response["parse_ok"]:
            pred_answer = llm.coerce_answer(data.get("answer"))
            pred_sp = (
                []
                if method == "nocontext"
                else llm.coerce_supporting_sentences(data.get("supporting_sentences"))
            )
        else:
            pred_answer, pred_sp = "", []

        paragraphs = contexts[example["id"]]
        records.append(
            build_record(
                example=example,
                method=method,
                pred_answer=pred_answer,
                pred_sp=pred_sp,
                context_paragraphs=paragraphs,
                retrieved_titles=[p["title"] for p in paragraphs],
                parse_ok=response["parse_ok"],
                parse_error=response["parse_error"],
                extra={
                    "n_hops": 0 if method == "nocontext" else 1,
                    "stop_reason": "no_retrieval" if method == "nocontext" else "single_shot",
                    "sub_questions": [],
                    "hops": hop_logs[example["id"]],
                    "n_unique_paragraphs_used": len(paragraphs),
                },
            )
        )
    return records
