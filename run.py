"""Entry point: python run.py --method baseline|iterative|nocontext|top6|gold|all --n 200

With --method all, baseline and iterative run first so the main comparison is on
disk before the controls, in case the daily request quota runs out partway.

Per-question results are cached, so re-running the same command after a quota
reset skips completed work.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Sequence

from src import llm, prompts, schemas
from src.baseline import SINGLE_CALL_METHODS, run_single_call_method, select_paragraphs
from src.dataset import load_examples
from src.iterative import MAX_HOPS, run_iterative
from src.metrics import METRIC_KEYS, aggregate
from src.retrieve import Retriever

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")

# baseline and iterative first: if the quota dies, the comparison still stands.
METHOD_ORDER = ["baseline", "iterative", "nocontext", "top6", "gold"]

SINGLE_CALL_BATCH = 5
ITERATIVE_BATCH = 3


def result_path(method: str, n: int, tag: str = "") -> str:
    suffix = f"_{tag}" if tag else ""
    return os.path.join(RESULTS_DIR, f"{method}_n{n}{suffix}.json")


# --------------------------------------------------------------- estimation


def _count_uncached(items: Sequence[tuple[str, str]], system: str, schema: dict, hop: int, max_batch: int) -> int:
    """Exact request count for a set of items, accounting for what is already cached."""
    schema_key = schemas.schema_name(schema)
    pending = [
        (qid, block)
        for qid, block in items
        if llm._cache_read(
            llm._cache_key(qid, prompts.PROMPT_VERSION, hop, system, block, schema_key)
        )
        is None
    ]
    if not pending:
        return 0
    return len(llm.plan_batches(pending, system, max_batch))


def estimate_requests(
    examples: Sequence[dict[str, Any]], retriever: Retriever, methods: Sequence[str]
) -> dict[str, Any]:
    """Predict request cost per condition before spending any of the daily quota.

    Single-call conditions are exact: the batches are planned for real, against the
    real prompts, minus anything already cached. Iterative is a range, because how
    many questions need a second hop is a property of the model's answers and is
    not knowable in advance.
    """
    report: dict[str, Any] = {"per_method": {}, "total_min": 0, "total_max": 0}

    for method in methods:
        if method in SINGLE_CALL_METHODS:
            items = []
            for example in examples:
                paragraphs, _ = select_paragraphs(example, retriever, method)
                block = (
                    prompts.nocontext_block(example["question"])
                    if method == "nocontext"
                    else prompts.answer_block(example["question"], paragraphs)
                )
                items.append((example["id"], block))
            system = prompts.NOCONTEXT_SYSTEM if method == "nocontext" else prompts.ANSWER_SYSTEM
            schema = schemas.NOCONTEXT_SCHEMA if method == "nocontext" else schemas.ANSWER_SCHEMA
            count = _count_uncached(items, system, schema, 0, SINGLE_CALL_BATCH)
            report["per_method"][method] = {"min": count, "max": count, "exact": True}
            report["total_min"] += count
            report["total_max"] += count

        elif method == "iterative":
            # Hop 1 is exact - every question makes that call.
            items = []
            for example in examples:
                paragraphs, _ = select_paragraphs(example, retriever, "baseline")
                items.append(
                    (example["id"], prompts.decide_block(example["question"], paragraphs, []))
                )
            hop1 = _count_uncached(
                items, prompts.DECIDE_SYSTEM, schemas.DECIDE_SCHEMA, 1, ITERATIVE_BATCH
            )
            per_round = math.ceil(len(examples) / ITERATIVE_BATCH)
            # Best case: every question answers at hop 1 (no hop 2, no forced round).
            # Worst case: every question runs the full depth.
            lo, hi = hop1, hop1 + 2 * per_round
            report["per_method"]["iterative"] = {
                "min": lo,
                "max": hi,
                "exact": False,
                "note": f"hop 1 exact ({hop1}); hops 2 and forced-answer add 0-{per_round} each",
            }
            report["total_min"] += lo
            report["total_max"] += hi

    return report


def print_estimate(report: dict[str, Any], n: int) -> None:
    print()
    print("  EXPECTED REQUEST COUNT")
    print("  " + "-" * 74)
    print(f"  {'condition':<14} {'requests':>18}   basis")
    for method, info in report["per_method"].items():
        if info["exact"]:
            span = f"{info['min']}"
            basis = f"exact: batches of {SINGLE_CALL_BATCH}, token-aware, minus cache"
        else:
            span = f"{info['min']} - {info['max']}"
            basis = info.get("note", "")
        print(f"  {method:<14} {span:>18}   {basis}")
    print("  " + "-" * 74)
    print(f"  {'TOTAL':<14} {report['total_min']} - {report['total_max']:<12}")
    print()
    print(f"  daily quota: {llm.QUOTA.count}/{llm.RPD_LIMIT} used, {llm.QUOTA.remaining} remaining")
    headroom = llm.QUOTA.remaining - report["total_max"]
    verdict = "fits with headroom" if headroom >= 0 else f"OVER by {-headroom} in the worst case"
    print(f"  worst-case headroom after this run: {headroom}  ({verdict})")
    minutes_lo = report["total_min"] / llm.RPM_LIMIT
    minutes_hi = report["total_max"] / llm.RPM_LIMIT
    print(f"  wall-clock floor at {llm.RPM_LIMIT} RPM: {minutes_lo:.0f} - {minutes_hi:.0f} minutes")


# ------------------------------------------------------------------ summary


def _subset(records: Sequence[dict[str, Any]], **conditions: Any) -> list[dict[str, Any]]:
    return [
        r for r in records if all(r.get(key) == value for key, value in conditions.items())
    ]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics overall, by type, and by type excluding short-context examples."""
    n = len(records)
    if not n:
        return {"n": 0}

    by_type: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_type.setdefault(r["type"], []).append(r)

    # Comparison questions reported twice. The short-context examples ship with an
    # incomplete distractor set, so retrieval is trivially easy on them and they
    # flatter every retrieval-based arm.
    comparison = by_type.get("comparison", [])
    comparison_full = [r for r in comparison if not r.get("short_context")]

    both = sum(1 for r in records if r.get("retrieval_recall", {}).get("both_gold"))
    any_gold = sum(1 for r in records if r.get("retrieval_recall", {}).get("any_gold"))
    gold_found = sum(r.get("retrieval_recall", {}).get("n_gold_found", 0) for r in records)

    stop_reasons: dict[str, int] = {}
    hop_distribution: dict[str, int] = {}
    for r in records:
        stop_reasons[r.get("stop_reason", "?")] = stop_reasons.get(r.get("stop_reason", "?"), 0) + 1
        key = str(r.get("n_hops", 0))
        hop_distribution[key] = hop_distribution.get(key, 0) + 1

    unique_paras = [r.get("n_unique_paragraphs_used", len(r.get("retrieved_titles", []))) for r in records]

    return {
        "n": n,
        "overall": aggregate(records),
        "by_type": {t: aggregate(rs) | {"n": len(rs)} for t, rs in sorted(by_type.items())},
        "comparison_excluding_short_context": (
            aggregate(comparison_full) | {"n": len(comparison_full)} if comparison else None
        ),
        "retrieval": {
            "both_gold_rate": both / n,
            "any_gold_rate": any_gold / n,
            "mean_gold_paragraphs_found": gold_found / n,
            "by_type": {
                t: {
                    "both_gold_rate": sum(1 for r in rs if r["retrieval_recall"]["both_gold"]) / len(rs),
                    "any_gold_rate": sum(1 for r in rs if r["retrieval_recall"]["any_gold"]) / len(rs),
                    "n": len(rs),
                }
                for t, rs in sorted(by_type.items())
            },
        },
        "context_budget": {
            "mean_unique_paragraphs": sum(unique_paras) / n,
            "max_unique_paragraphs": max(unique_paras) if unique_paras else 0,
            "min_unique_paragraphs": min(unique_paras) if unique_paras else 0,
            "hop_distribution": dict(sorted(hop_distribution.items())),
            "mean_hops": sum(r.get("n_hops", 0) for r in records) / n,
            "mean_subquestions": sum(len(r.get("sub_questions", [])) for r in records) / n,
        },
        "diagnostics": {
            "parse_failure_rate": sum(1 for r in records if not r.get("parse_ok", True)) / n,
            "n_parse_failures": sum(1 for r in records if not r.get("parse_ok", True)),
            "mean_invalid_citations": sum(r.get("n_invalid_citations", 0) for r in records) / n,
            "n_with_invalid_citations": sum(1 for r in records if r.get("n_invalid_citations", 0) > 0),
            "stop_reasons": stop_reasons,
        },
    }


def print_summary(method: str, summary: dict[str, Any]) -> None:
    o = summary["overall"]
    print()
    print(f"  --- {method} (n={summary['n']}) " + "-" * max(4, 52 - len(method)))
    print(
        f"    answer   EM {o['em']:.3f}  F1 {o['f1']:.3f}   |   "
        f"sup-fact EM {o['sp_em']:.3f}  F1 {o['sp_f1']:.3f}   |   "
        f"joint EM {o['joint_em']:.3f}  F1 {o['joint_f1']:.3f}"
    )
    for t, s in summary["by_type"].items():
        print(
            f"    {t:<11} n={s['n']:<4} answer F1 {s['f1']:.3f}   sp F1 {s['sp_f1']:.3f}   "
            f"joint F1 {s['joint_f1']:.3f}"
        )
    ces = summary.get("comparison_excluding_short_context")
    if ces:
        print(
            f"    {'comparison*':<11} n={ces['n']:<4} answer F1 {ces['f1']:.3f}   sp F1 {ces['sp_f1']:.3f}   "
            f"joint F1 {ces['joint_f1']:.3f}   (* excluding short_context)"
        )
    r = summary["retrieval"]
    print(
        f"    retrieval: both-gold {r['both_gold_rate']:.1%}   any-gold {r['any_gold_rate']:.1%}   "
        f"mean gold found {r['mean_gold_paragraphs_found']:.2f}/2"
    )
    for t, rt in r["by_type"].items():
        print(f"      {t:<11} both-gold {rt['both_gold_rate']:.1%}   any-gold {rt['any_gold_rate']:.1%}")
    c = summary["context_budget"]
    print(
        f"    context: mean unique paragraphs {c['mean_unique_paragraphs']:.2f} "
        f"(min {c['min_unique_paragraphs']}, max {c['max_unique_paragraphs']})   "
        f"mean hops {c['mean_hops']:.2f}   mean sub-qs {c['mean_subquestions']:.2f}"
    )
    print(f"    hop distribution: {c['hop_distribution']}")
    d = summary["diagnostics"]
    print(
        f"    diagnostics: parse failures {d['n_parse_failures']} ({d['parse_failure_rate']:.1%})   "
        f"invalid citations on {d['n_with_invalid_citations']} questions"
    )
    print(f"    stop reasons: {d['stop_reasons']}")


def print_records(records: list[dict[str, Any]], limit: int | None = None) -> None:
    """Per-question detail for manual inspection before scaling a run."""
    for i, r in enumerate(records if limit is None else records[:limit]):
        m = r.get("metrics", {})
        print()
        print("=" * 100)
        print(f"[{i + 1}] {r['id']}   type={r['type']}   method={r['method']}")
        print(f"  Q            : {r['question']}")
        for j, sq in enumerate(r.get("sub_questions", []), 1):
            print(f"  sub-q {j}      : {sq}")
        for hop in r.get("hops", []):
            titles = ", ".join(h["title"] for h in hop.get("retrieved", [])) or "(none)"
            print(f"  hop {hop['hop']} [{hop.get('decision', '-')}] query={hop['query'][:64]!r}")
            print(f"         retrieved: {titles}")
            if hop.get("rejected_subquestion"):
                print(f"         rejected repeat: {hop['rejected_subquestion']!r}")
        rr = r.get("retrieval_recall", {})
        print(f"  gold titles  : {r.get('gold_titles', [])}")
        print(
            f"  retrieval    : found {rr.get('n_gold_found', 0)}/2 gold"
            + (f"   MISSED {rr.get('gold_missed')}" if rr.get("gold_missed") else "   (both found)")
        )
        print(f"  gold answer  : {r['gold_answer']!r}")
        print(f"  pred answer  : {r['pred_answer']!r}")
        print(f"  gold SP      : {[tuple(x) for x in r.get('gold_supporting_facts', [])]}")
        print(f"  pred SP      : {[tuple(x) for x in r.get('pred_supporting_facts', [])]}")
        if r.get("n_invalid_citations"):
            print(f"  !! invalid citations (not in shown context): {r['invalid_citations']}")
        if not r.get("parse_ok", True):
            print(f"  !! PARSE FAILURE: {r.get('parse_error')}")
        print(
            f"  scores       : answer EM {m.get('em', 0):.0f}  F1 {m.get('f1', 0):.3f}   |   "
            f"sp EM {m.get('sp_em', 0):.0f}  F1 {m.get('sp_f1', 0):.3f}   |   "
            f"joint F1 {m.get('joint_f1', 0):.3f}"
        )
        print(
            f"  stop reason  : {r.get('stop_reason')}   hops: {r.get('n_hops')}   "
            f"unique paragraphs: {r.get('n_unique_paragraphs_used')}"
        )


# ---------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-hop RAG with query decomposition")
    parser.add_argument("--method", default="all", choices=[*METHOD_ORDER, "all"])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1, help="kept at 1: the 15 RPM limiter is the bottleneck")
    parser.add_argument("--inspect", action="store_true", help="print per-question detail")
    parser.add_argument("--inspect-limit", type=int, default=None)
    parser.add_argument("--tag", default="")
    parser.add_argument("--estimate-only", action="store_true", help="print request cost and exit")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--single-batch", type=int, default=SINGLE_CALL_BATCH)
    parser.add_argument("--iterative-batch", type=int, default=ITERATIVE_BATCH)
    args = parser.parse_args()

    methods = METHOD_ORDER if args.method == "all" else [args.method]

    print("=" * 100)
    print(f"RUN  methods={methods}  n={args.n}")
    print(f"     provider={llm.PROVIDER}  model={llm.MODEL}  prompt_version={prompts.PROMPT_VERSION}")
    print(
        f"     batching: {args.single_batch}/request single-call, {args.iterative_batch}/request iterative"
        f"   limits: {llm.RPM_LIMIT} RPM / {llm.RPD_LIMIT} RPD"
    )
    print("=" * 100)

    examples = load_examples(args.n)
    retriever = Retriever()
    if any(m in ("baseline", "top6", "iterative") for m in methods):
        retriever.warm(examples)

    report = estimate_requests(examples, retriever, methods)
    print_estimate(report, args.n)

    if args.estimate_only:
        return 0

    if report["total_max"] > llm.QUOTA.remaining:
        print()
        print(
            f"  NOTE: worst case ({report['total_max']}) exceeds remaining quota "
            f"({llm.QUOTA.remaining}). The run will go as far as it can and stop cleanly; "
            f"re-run after the reset to finish."
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summaries: dict[str, Any] = {}
    stopped_early: str | None = None

    for method in methods:
        print()
        print(f"  running {method} on {len(examples)} questions ...")
        started = time.time()
        last_report = [0.0]

        def on_progress(done: int, total: int) -> None:
            now = time.time()
            if now - last_report[0] < 5 and done < total:
                return
            last_report[0] = now
            print(
                f"    {method:<10} {done:>4}/{total} questions   "
                f"{llm.QUOTA.count}/{llm.RPD_LIMIT} daily requests   {time.time() - started:>5.0f}s",
                file=sys.stderr,
                flush=True,
            )

        try:
            if method == "iterative":
                records = run_iterative(
                    examples, retriever, k=2, max_hops=MAX_HOPS,
                    batch_size=args.iterative_batch, on_progress=on_progress,
                )
            else:
                records = run_single_call_method(
                    examples, retriever, method,
                    batch_size=args.single_batch, on_progress=on_progress,
                )
        except llm.RpdExceeded as exc:
            print()
            print("=" * 100)
            print(f"  DAILY QUOTA EXHAUSTED during '{method}'")
            print(f"  {exc}")
            print()
            print(f"  Completed conditions this session: {list(summaries)}")
            print(f"  Everything finished is cached. Re-run the same command after the reset;")
            print(f"  it will skip completed work and pick up inside '{method}'.")
            print("=" * 100)
            stopped_early = method
            break

        elapsed = time.time() - started
        retriever.save_cache()

        summary = summarize(records)
        summary["elapsed_seconds"] = round(elapsed, 1)
        summaries[method] = summary
        print_summary(method, summary)

        if args.inspect:
            print_records(records, args.inspect_limit)

        if not args.no_save:
            path = result_path(method, args.n, args.tag)
            with open(path, "w") as fh:
                json.dump(
                    {
                        "config": {
                            "method": method,
                            "n": args.n,
                            "provider": llm.PROVIDER,
                            "model": llm.MODEL,
                            "prompt_version": prompts.PROMPT_VERSION,
                            "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
                            "max_hops": MAX_HOPS,
                            "retrieval_k": 6 if method == "top6" else 2,
                            "batch_size": args.iterative_batch if method == "iterative" else args.single_batch,
                        },
                        "summary": summary,
                        "records": records,
                    },
                    fh,
                    indent=2,
                )
            print(f"    saved -> {os.path.relpath(path, ROOT)}")

    print()
    print("=" * 100)
    print("LLM USAGE")
    for key, value in llm.USAGE.as_dict().items():
        print(f"  {key:<32} {value}")
    print("=" * 100)
    return 1 if stopped_early else 0


if __name__ == "__main__":
    sys.exit(main())
