"""Offline pipeline test using a mocked Gemini client.

Covers retrieval, batching, the hop loop, stopping conditions, citation
validation, scoring and record assembly without any API calls.

    python -m tests.test_pipeline_mock
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile

from src import llm, prompts, schemas
from src.baseline import run_single_call_method
from src.dataset import gold_titles, load_examples
from src.iterative import is_repeat, run_iterative
from src.retrieve import Retriever

FAILURES: list[str] = []
_ID_RE = re.compile(r"===== BEGIN question_id=(\S+) =====")


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  PASS  {message}")
    else:
        print(f"  FAIL  {message}")
        FAILURES.append(message)


def ids_in(user: str) -> list[str]:
    return _ID_RE.findall(user)


def fresh_cache() -> None:
    """Wipe the test cache so each scenario starts from a known-cold state.

    Without this, scenarios contaminate each other - and in one real case they
    legitimately share keys, since `gold` and `baseline` build an identical prompt
    whenever top-2 retrieval happens to return exactly the gold pair in order.
    """
    shutil.rmtree(llm.CACHE_DIR, ignore_errors=True)


class MockGemini:
    """Stands in for llm._generate. Builds a schema-shaped array response."""

    def __init__(self, responder, drop: set[str] | None = None):
        self.responder = responder
        self.drop = drop or set()
        self.requests: list[dict] = []

    def __call__(self, system, user, schema, max_retries=6):
        qids = ids_in(user)
        self.requests.append({"qids": qids, "system": system, "user": user, "size": len(qids)})
        elements = [
            self.responder(qid, user, schema) for qid in qids if qid not in self.drop
        ]
        return {"text": json.dumps(elements)}


def with_mock(responder, fn, drop=None):
    original = llm._generate
    mock = MockGemini(responder, drop)
    llm._generate = mock
    try:
        return fn(), mock
    finally:
        llm._generate = original


def answer_responder(answer="placeholder", sents=None):
    def responder(qid, user, schema):
        element = {"question_id": qid, "answer": answer}
        if schema is not schemas.NOCONTEXT_SCHEMA:
            element["supporting_sentences"] = sents or []
        return element

    return responder


def main() -> int:
    tmp_cache = tempfile.mkdtemp(prefix="mhrag-test-cache-")
    original_cache = llm.CACHE_DIR
    llm.CACHE_DIR = tmp_cache

    try:
        examples = load_examples(20)
        retriever = Retriever()
        retriever.warm(examples)
        ex = examples[0]

        print("=" * 78)
        print("OFFLINE PIPELINE TEST (mocked Gemini)")
        print("=" * 78)

        # -------------------------------------------------------- batch planning
        print()
        print("Batch planning:")
        items = [(f"q{i}", "x" * 100) for i in range(23)]
        batches = llm.plan_batches(items, "sys", max_batch=5)
        check(len(batches) == 5, "23 items at batch 5 -> 5 requests")
        check([len(b) for b in batches] == [5, 5, 5, 5, 3], "final batch holds the remainder")
        check(
            all(len(b) <= 5 for b in batches) and sum(len(b) for b in batches) == 23,
            "every item assigned exactly once",
        )

        big = [(f"q{i}", "x" * 400_000) for i in range(4)]
        big_batches = llm.plan_batches(big, "sys", max_batch=5)
        check(len(big_batches) == 4, "oversized blocks split down to one per request")
        check(
            all(len(b) == 1 for b in big_batches),
            "token budget overrides batch size, never packs past the limit",
        )

        # Prefix stability keeps earlier batches reusable from cache as n grows.
        items200 = [(f"q{i}", f"block {i}" * 20) for i in range(200)]
        first20 = llm.plan_batches(items200[:20], "sys", 5)
        of200 = llm.plan_batches(items200, "sys", 5)
        check(
            [[q for q, _ in b] for b in first20] == [[q for q, _ in b] for b in of200[: len(first20)]],
            "batching is prefix-stable: first 20 group identically at n=20 and n=200",
        )

        # ------------------------------------------------------ quota classification
        print()
        print("Quota error classification:")

        class Err(Exception):
            def __init__(self, msg, code=429):
                super().__init__(msg)
                self.code = code

        check(
            llm.classify_quota_error(
                Err("429 RESOURCE_EXHAUSTED quota_id: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
            ) == "rpd",
            "per-day 429 classified as RPD (stop cleanly)",
        )
        check(
            llm.classify_quota_error(
                Err("429 RESOURCE_EXHAUSTED quota_id: GenerateRequestsPerMinutePerProjectPerModel")
            ) == "rpm",
            "per-minute 429 classified as RPM (retry after wait)",
        )
        check(
            llm.classify_quota_error(Err("500 internal error", code=500)) == "other",
            "non-429 classified as other",
        )
        check(
            llm.classify_quota_error(Err("429 exceeded requests per day limit")) == "rpd",
            "prose 'per day' phrasing also classified as RPD",
        )

        print()
        print("Rate limiter:")
        limiter = llm.RateLimiter(limit=3, window=60.0)
        waits = [limiter.acquire() for _ in range(3)]
        check(all(w == 0.0 for w in waits), "acquisitions under the limit do not block")
        check(len(limiter._times) == 3, "limiter tracks the window contents")

        fast = llm.RateLimiter(limit=2, window=0.4)
        fast.acquire(), fast.acquire()
        check(fast.acquire() > 0, "the request over the limit is made to wait")

        # ------------------------------------------------------------- coercion
        print()
        print("Citation coercion (schema shape + drift):")
        check(
            llm.coerce_supporting_sentences([{"title": "A", "sent_id": 2}]) == [("A", 2)],
            "coerces the schema's object form",
        )
        check(
            llm.coerce_supporting_sentences([["A", 0], ["B", "1"]]) == [("A", 0), ("B", 1)],
            "still accepts pair form and stringified ints",
        )
        check(llm.coerce_supporting_sentences(None) == [], "handles null")
        check(
            llm.coerce_supporting_sentences([{"title": "A", "sent_id": 0}, {"title": "A", "sent_id": 0}])
            == [("A", 0)],
            "dedupes repeated citations",
        )
        check(llm.coerce_answer(True) == "yes", "coerces boolean answer to yes")
        check(llm.coerce_answer("") == "", "empty string stays empty")

        print()
        print("Array parsing:")
        check(llm._parse_array('[{"question_id":"a"}]') is not None, "parses bare array")
        check(llm._parse_array('```json\n[{"question_id":"a"}]\n```') is not None, "parses fenced array")
        check(llm._parse_array('{"results":[{"question_id":"a"}]}') is not None, "unwraps object-wrapped array")
        check(llm._parse_array("not json") is None, "returns None on garbage")

        print()
        print("Repeat detection (stopping condition 3):")
        check(is_repeat("Who directed Sinister?", ["Who directed Sinister?"])[0], "exact repeat caught")
        check(is_repeat("who directed Sinister", ["Who directed Sinister?"])[0], "repeat caught after normalization")
        check(not is_repeat("What nationality is Ed Wood?", ["Who directed Sinister?"])[0], "distinct sub-question passes")
        check(is_repeat("", [])[0], "empty sub-question treated as a loop")

        # ------------------------------------------------- single-call methods
        for method, expect_sp in [("nocontext", False), ("baseline", True), ("top6", True), ("gold", True)]:
            print()
            print(f"Method: {method}")
            fresh_cache()
            sents = [{"title": sf[0], "sent_id": sf[1]} for sf in ex["supporting_facts"]]
            (records, mock) = with_mock(
                answer_responder(ex["answer"], sents),
                lambda: run_single_call_method(examples, retriever, method, batch_size=5),
            )
            check(len(records) == 20, f"{method}: 20 records returned")
            check(len(mock.requests) == 4, f"{method}: 20 questions in 4 requests of 5")
            check(all(r["method"] == method for r in records), f"{method}: records tagged")
            first = records[0]
            if method == "nocontext":
                check(first["n_context_paragraphs"] == 0, "nocontext sends no paragraphs")
                check(first["pred_supporting_facts"] == [], "nocontext predicts no supporting facts")
                check(first["metrics"]["joint_f1"] == 0.0, "nocontext joint F1 structurally zero")
            elif method == "baseline":
                check(first["n_context_paragraphs"] == 2, "baseline sends 2 paragraphs")
            elif method == "top6":
                check(first["n_context_paragraphs"] == 6, "top6 sends 6 paragraphs")
                check(
                    len(set(first["retrieved_titles"])) == 6,
                    "top6 paragraphs are distinct",
                )
            elif method == "gold":
                check(sorted(first["retrieved_titles"]) == sorted(gold_titles(ex)), "gold sends exactly the gold pair")
                check(first["retrieval_recall"]["both_gold"], "gold recall is 2/2 by construction")
                check(first["metrics"]["em"] == 1.0, "gold + correct answer scores EM 1.0")

        # ------------------------------------------------------------- caching
        print()
        print("Per-question caching (resumability):")
        fresh_cache()
        sents = [{"title": sf[0], "sent_id": sf[1]} for sf in ex["supporting_facts"]]
        (_, mock1) = with_mock(
            answer_responder("cached-run", sents),
            lambda: run_single_call_method(examples[:10], retriever, "baseline", batch_size=5),
        )
        (_, mock2) = with_mock(
            answer_responder("SHOULD-NOT-APPEAR", sents),
            lambda: run_single_call_method(examples[:10], retriever, "baseline", batch_size=5),
        )
        check(len(mock1.requests) == 2 and len(mock2.requests) == 0, "second identical run makes zero requests")

        (recs3, mock3) = with_mock(
            answer_responder("SHOULD-NOT-APPEAR", sents),
            lambda: run_single_call_method(examples[:10], retriever, "baseline", batch_size=3),
        )
        check(len(mock3.requests) == 0, "cache survives a change of batch size")
        check(
            all(r["pred_answer"] == "cached-run" for r in recs3),
            "regrouped run returns the originally cached answers",
        )

        (_, mock4) = with_mock(
            answer_responder("second-half", sents),
            lambda: run_single_call_method(examples, retriever, "baseline", batch_size=5),
        )
        check(
            len(mock4.requests) == 2,
            "extending 10 -> 20 questions only pays for the new ones",
        )

        # -------------------------------------------------------- missing IDs
        print()
        print("Missing-question-ID recovery:")
        fresh_cache()
        dropped = {examples[1]["id"], examples[7]["id"]}
        (records, mock) = with_mock(
            answer_responder("recovered", sents),
            lambda: run_single_call_method(examples[:10], retriever, "gold", batch_size=5),
            drop=dropped,
        )
        retry_requests = mock.requests[2:]
        check(bool(retry_requests), "a retry round was attempted for the dropped IDs")
        check(
            all(set(rq["qids"]) <= dropped for rq in retry_requests),
            "retries carry only the missing IDs, never the ones already answered",
        )
        check(
            any(len(rq["qids"]) < 5 for rq in retry_requests),
            "retry batches shrink toward singletons",
        )
        check(len(records) == 10, "all 10 questions still produce records despite dropped IDs")
        check(
            all(not r["parse_ok"] for r in records if r["id"] in dropped),
            "permanently missing IDs are flagged as parse failures, not scored as wrong",
        )
        check(
            all(r["parse_ok"] for r in records if r["id"] not in dropped),
            "unaffected questions in the same batch still succeed",
        )

        # ------------------------------------------------------------ iterative
        print()
        print("Method: iterative - stop condition 1 (model can answer at hop 1)")
        fresh_cache()

        def can_answer_now(qid, user, schema):
            return {
                "question_id": qid, "can_answer": True, "answer": "early",
                "supporting_sentences": [], "next_question": "",
            }

        (records, mock) = with_mock(
            can_answer_now, lambda: run_iterative(examples, retriever, batch_size=3)
        )
        check(all(r["stop_reason"] == "model_can_answer" for r in records), "all stop on can_answer")
        check(all(r["n_hops"] == 1 for r in records), "all used exactly one hop")
        check(len(mock.requests) == 7, "20 questions at batch 3 -> 7 requests, no forced round")
        check(all(r["pred_answer"] == "early" for r in records), "answer taken from the decision step")
        check(all(r["n_unique_paragraphs_used"] == 2 for r in records), "one hop accumulates 2 paragraphs")

        print()
        print("Method: iterative - stop condition 2 (hop limit)")
        fresh_cache()
        counter = {"n": 0}

        def always_defer(qid, user, schema):
            if schema is schemas.DECIDE_SCHEMA:
                counter["n"] += 1
                return {
                    "question_id": qid, "can_answer": False, "answer": "",
                    "supporting_sentences": [],
                    "next_question": f"Distinct follow-up {counter['n']} about entity {counter['n']}?",
                }
            return {"question_id": qid, "answer": "forced", "supporting_sentences": []}

        (records, mock) = with_mock(
            always_defer, lambda: run_iterative(examples, retriever, batch_size=3)
        )
        check(all(r["stop_reason"] == "hop_limit" for r in records), "all stop at the hop cap")
        check(all(r["n_hops"] == 3 for r in records), "all used the full 3 hops")
        check(all(len(r["sub_questions"]) == 2 for r in records), "both sub-questions logged")
        check(all(r["pred_answer"] == "forced" for r in records), "final answer from the forced step")
        check(len(mock.requests) == 21, "2 decide rounds + 1 forced round at batch 3 = 21 requests")
        check(
            all(len(rq["qids"]) <= 3 for rq in mock.requests),
            "iterative never exceeds its smaller batch size",
        )
        check(
            all(r["n_unique_paragraphs_used"] == 6 for r in records),
            "3 hops x top-2 accumulate 6 unique paragraphs",
        )
        check(
            all(len(set(r["retrieved_titles"])) == len(r["retrieved_titles"]) for r in records),
            "accumulated paragraphs are deduplicated across hops",
        )

        print()
        print("Method: iterative - stop condition 3 (repeated sub-question)")
        fresh_cache()

        def always_same(qid, user, schema):
            if schema is schemas.DECIDE_SCHEMA:
                return {
                    "question_id": qid, "can_answer": False, "answer": "",
                    "supporting_sentences": [],
                    "next_question": "What is the one thing I keep asking about?",
                }
            return {"question_id": qid, "answer": "forced-after-loop", "supporting_sentences": []}

        (records, _) = with_mock(
            always_same, lambda: run_iterative(examples, retriever, batch_size=3)
        )
        check(all(r["stop_reason"] == "repeated_subquestion" for r in records), "loop detected")
        check(all(r["n_hops"] == 2 for r in records), "breaks on the second identical sub-question")
        check(all(r["pred_answer"] == "forced-after-loop" for r in records), "forces an answer after the loop")

        print()
        print("Method: iterative - decision parse failure falls through to forced answer")
        fresh_cache()

        def bad_decision(qid, user, schema):
            if schema is schemas.DECIDE_SCHEMA:
                return {"question_id": qid, "garbage": True}
            return {"question_id": qid, "answer": "fallback", "supporting_sentences": []}

        (records, _) = with_mock(
            bad_decision, lambda: run_iterative(examples, retriever, batch_size=3)
        )
        check(all(r["pred_answer"] == "fallback" for r in records), "still answers from accumulated context")
        check(all(r["parse_ok"] for r in records), "final answer parsed, so not marked a parse failure")

        print()
        print("Method: iterative - mixed population (the realistic case)")
        fresh_cache()

        answers_early = {e["id"] for e in examples[::3]}
        hop_seen: dict[str, int] = {}

        def mixed(qid, user, schema):
            if schema is schemas.DECIDE_SCHEMA:
                if qid in answers_early:
                    return {
                        "question_id": qid, "can_answer": True, "answer": "done-early",
                        "supporting_sentences": [{"title": "T", "sent_id": 0}], "next_question": "",
                    }
                # Must differ per hop, or the repeat detector correctly fires and
                # the question stops before reaching the hop limit.
                hop_seen[qid] = hop_seen.get(qid, 0) + 1
                nth = hop_seen[qid]
                return {
                    "question_id": qid, "can_answer": False, "answer": "",
                    "supporting_sentences": [],
                    "next_question": f"Follow-up {nth} for {qid[:6]}: which {'director' if nth == 1 else 'birthplace'}?",
                }
            return {"question_id": qid, "answer": "forced-answer", "supporting_sentences": []}

        (records, mock) = with_mock(mixed, lambda: run_iterative(examples, retriever, batch_size=3))
        reasons = {r["stop_reason"] for r in records}
        check(len(records) == 20, "mixed population: every question produces a record")
        check("model_can_answer" in reasons and "hop_limit" in reasons, "both outcomes present")
        check(
            all(1 <= r["n_hops"] <= 3 for r in records),
            "hop counts stay within bounds for every question",
        )
        early = [r for r in records if r["stop_reason"] == "model_can_answer"]
        late = [r for r in records if r["stop_reason"] == "hop_limit"]
        check(
            all(r["n_unique_paragraphs_used"] == 2 for r in early),
            "questions answering at hop 1 use only 2 paragraphs",
        )
        check(
            all(r["n_unique_paragraphs_used"] == 6 for r in late),
            "questions running full depth use 6 paragraphs",
        )
        check(
            all(len(rq["qids"]) <= 3 for rq in mock.requests),
            "later rounds re-batch survivors within the size cap",
        )

        print()
        print("=" * 78)
        if FAILURES:
            print(f"RESULT: FAIL - {len(FAILURES)} failing check(s)")
            for f in FAILURES:
                print(f"  - {f}")
            print("=" * 78)
            return 1
        print("RESULT: PASS - all pipeline checks passed.")
        print("=" * 78)
        return 0
    finally:
        llm.CACHE_DIR = original_cache
        shutil.rmtree(tmp_cache, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
