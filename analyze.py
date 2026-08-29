"""Aggregate results and produce tables, charts and error-analysis candidates.

Reads the per-question JSON in results/ and needs no API access, so it can be
rerun freely.

    python analyze.py --n 200
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Any, Sequence

from src.metrics import METRIC_KEYS, aggregate, normalize_answer

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")

METHOD_ORDER = ["nocontext", "baseline", "top6", "iterative", "gold"]
METHOD_LABELS = {
    "nocontext": "No context\n(closed book)",
    "baseline": "Baseline\n(top-2)",
    "top6": "Top-6 control",
    "iterative": "Iterative\n(decomposition)",
    "gold": "Gold context\n(ceiling)",
}


def load_results(n: int) -> dict[str, list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = {}
    for method in METHOD_ORDER:
        path = os.path.join(RESULTS_DIR, f"{method}_n{n}.json")
        if os.path.exists(path):
            with open(path) as fh:
                results[method] = json.load(fh)["records"]
    if not results:
        raise SystemExit(f"No results found in {RESULTS_DIR} for n={n}. Run run.py first.")
    return results


def fmt(value: float, width: int = 6) -> str:
    return f"{value:>{width}.3f}"


def subset(records: Sequence[dict[str, Any]], **conditions: Any) -> list[dict[str, Any]]:
    return [r for r in records if all(r.get(k) == v for k, v in conditions.items())]


# ------------------------------------------------------------------- sections


def section_headline(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## Headline results\n")
    out.append(
        "| method | answer EM | answer F1 | sup-fact EM | sup-fact F1 | joint EM | joint F1 |"
    )
    out.append("|---|---|---|---|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results:
            continue
        a = aggregate(results[method])
        label = METHOD_LABELS[method].replace("\n", " ")
        out.append(
            f"| {label} | {a['em']:.3f} | {a['f1']:.3f} | {a['sp_em']:.3f} | "
            f"{a['sp_f1']:.3f} | {a['joint_em']:.3f} | {a['joint_f1']:.3f} |"
        )
    out.append("")


def section_by_type(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## Primary breakdown: bridge vs comparison\n")
    out.append(
        "> Hypothesis, stated before the run: iterative decomposition should improve bridge "
        "questions substantially and comparison questions much less. Bridge questions chain - "
        "the second entity is unknown until the first is resolved, which single-shot retrieval "
        "cannot do. Comparison questions name both entities up front.\n"
    )
    out.append("| method | bridge answer F1 | comparison answer F1 | bridge joint F1 | comparison joint F1 |")
    out.append("|---|---|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results:
            continue
        bridge = aggregate(subset(results[method], type="bridge"))
        comparison = aggregate(subset(results[method], type="comparison"))
        label = METHOD_LABELS[method].replace("\n", " ")
        out.append(
            f"| {label} | {bridge['f1']:.3f} | {comparison['f1']:.3f} | "
            f"{bridge['joint_f1']:.3f} | {comparison['joint_f1']:.3f} |"
        )
    out.append("")

    if "baseline" in results and "iterative" in results:
        deltas = []
        for qtype in ("bridge", "comparison"):
            b = aggregate(subset(results["baseline"], type=qtype))
            i = aggregate(subset(results["iterative"], type=qtype))
            n = len(subset(results["baseline"], type=qtype))
            deltas.append((qtype, n, i["f1"] - b["f1"], i["joint_f1"] - b["joint_f1"]))
        out.append("Baseline to iterative:\n")
        out.append("| question type | n | delta answer F1 | delta joint F1 |")
        out.append("|---|---|---|---|")
        for qtype, n, d_f1, d_joint in deltas:
            out.append(f"| {qtype} | {n} | {d_f1:+.3f} | {d_joint:+.3f} |")
        out.append("")

    # Comparison reported twice: short-context examples have a truncated distractor
    # set, so retrieval is trivially easy on them and they flatter every arm.
    out.append("Comparison subset, excluding short-context examples.")
    out.append(
        "A few HotpotQA dev examples ship with fewer than 10 paragraphs. Retrieval is trivially "
        "easy there, so they are excluded here as a robustness check.\n"
    )
    out.append("| method | comparison F1 (all) | n | comparison F1 (full context only) | n |")
    out.append("|---|---|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results:
            continue
        all_comp = subset(results[method], type="comparison")
        full_comp = [r for r in all_comp if not r.get("short_context")]
        label = METHOD_LABELS[method].replace("\n", " ")
        out.append(
            f"| {label} | {aggregate(all_comp)['f1']:.3f} | {len(all_comp)} | "
            f"{aggregate(full_comp)['f1']:.3f} | {len(full_comp)} |"
        )
    out.append("")


def section_level(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## Breakdown by difficulty level\n")
    levels = Counter(r["level"] for r in next(iter(results.values())))
    if len(levels) == 1:
        only = next(iter(levels))
        out.append(
            f"Not reportable. Every question in the HotpotQA distractor validation split carries "
            f"`level = {only}` - all {sum(levels.values())} in this sample and all 7,405 in the "
            f"full split. The easy and medium labels exist only in the train split, so this "
            f"breakdown has a single cell.\n"
        )
    else:
        out.append("| method | " + " | ".join(sorted(levels)) + " |")
        out.append("|---" * (len(levels) + 1) + "|")
        for method in METHOD_ORDER:
            if method not in results:
                continue
            cells = [
                f"{aggregate(subset(results[method], level=lv))['f1']:.3f}" for lv in sorted(levels)
            ]
            out.append(f"| {METHOD_LABELS[method]} | " + " | ".join(cells) + " |")
        out.append("")


def section_retrieval(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## Retrieval recall\n")
    out.append(
        "Measured independently of answer quality: did the paragraphs given to the model "
        "contain the gold pair? Separates retrieval failure from generation failure.\n"
    )
    out.append("| method | both gold | one gold | neither | mean gold found | mean unique paragraphs |")
    out.append("|---|---|---|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results or method == "nocontext":
            continue
        records = results[method]
        n = len(records)
        counts = Counter(r["retrieval_recall"]["n_gold_found"] for r in records)
        mean_found = sum(r["retrieval_recall"]["n_gold_found"] for r in records) / n
        mean_paras = sum(r.get("n_unique_paragraphs_used", 0) for r in records) / n
        label = METHOD_LABELS[method].replace("\n", " ")
        out.append(
            f"| {label} | {counts[2] / n:.1%} | {counts[1] / n:.1%} | {counts[0] / n:.1%} | "
            f"{mean_found:.2f}/2 | {mean_paras:.2f} |"
        )
    out.append("")

    out.append("Retrieval recall by question type (both gold found):\n")
    out.append("| method | bridge | comparison |")
    out.append("|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results or method == "nocontext":
            continue
        cells = []
        for qtype in ("bridge", "comparison"):
            rs = subset(results[method], type=qtype)
            cells.append(f"{sum(1 for r in rs if r['retrieval_recall']['both_gold']) / len(rs):.1%}")
        out.append(f"| {METHOD_LABELS[method].replace(chr(10), ' ')} | " + " | ".join(cells) + " |")
    out.append("")


def section_context_budget(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## The context-budget control\n")
    out.append(
        "Iterative accumulates paragraphs across hops, so it can end up with more context than "
        "a top-2 baseline. If the gain came from context volume rather than better queries, a "
        "single-shot retriever with the same budget would match it. `top6` is that control.\n"
    )
    if "iterative" in results and "top6" in results:
        it = results["iterative"]
        mean_paras = sum(r.get("n_unique_paragraphs_used", 0) for r in it) / len(it)
        it_agg, t6_agg = aggregate(it), aggregate(results["top6"])
        out.append(
            f"- Iterative uses {mean_paras:.2f} unique paragraphs on average (after cross-hop "
            f"deduplication), against 6.00 for the top-6 control.\n"
            f"- Iterative answer F1 {it_agg['f1']:.3f} vs top-6 {t6_agg['f1']:.3f} "
            f"({it_agg['f1'] - t6_agg['f1']:+.3f}); joint F1 {it_agg['joint_f1']:.3f} vs "
            f"{t6_agg['joint_f1']:.3f} ({it_agg['joint_f1'] - t6_agg['joint_f1']:+.3f}).\n"
        )
        verdict = (
            "Iterative scores higher at a smaller context budget, which attributes the gain to "
            "query decomposition rather than context volume."
            if mean_paras < 6.0 and it_agg["f1"] > t6_agg["f1"]
            else "See the numbers above - the control does not cleanly separate the two effects."
        )
        out.append(f"Verdict: {verdict}\n")

    if "iterative" in results:
        out.append("Hops used, and whether more hops score better:\n")
        by_hops: dict[int, list[dict]] = {}
        for r in results["iterative"]:
            by_hops.setdefault(r.get("n_hops", 0), []).append(r)
        out.append("| hops used | n | answer F1 | joint F1 | both-gold recall |")
        out.append("|---|---|---|---|---|")
        for hops in sorted(by_hops):
            rs = by_hops[hops]
            a = aggregate(rs)
            recall = sum(1 for r in rs if r["retrieval_recall"]["both_gold"]) / len(rs)
            out.append(f"| {hops} | {len(rs)} | {a['f1']:.3f} | {a['joint_f1']:.3f} | {recall:.1%} |")
        out.append("")
        out.append(
            "This is selection rather than causation: questions answerable at hop 1 are the "
            "easier ones, so lower scores at higher hop counts reflect question difficulty, not "
            "harm caused by additional hops.\n"
        )

        stop = Counter(r.get("stop_reason") for r in results["iterative"])
        out.append("Stopping reasons:\n")
        out.append("| reason | n | share |")
        out.append("|---|---|---|")
        total = len(results["iterative"])
        for reason, count in stop.most_common():
            out.append(f"| `{reason}` | {count} | {count / total:.1%} |")
        out.append("")


def section_contamination(results: dict[str, list[dict]], out: list[str]) -> None:
    if "nocontext" not in results or "baseline" not in results:
        return
    out.append("## Closed-book control and retrieval quality\n")

    nc = {r["id"]: r for r in results["nocontext"]}
    base = results["baseline"]
    nc_agg = aggregate(results["nocontext"])
    base_agg = aggregate(base)

    out.append(
        f"The closed-book condition scores {nc_agg['f1']:.3f} answer F1 with no context. HotpotQA "
        f"is a public 2018 dataset, so a large part of this is recall of memorized answers rather "
        f"than reasoning.\n"
    )

    hit = [r for r in base if r["retrieval_recall"]["both_gold"]]
    miss = [r for r in base if not r["retrieval_recall"]["both_gold"]]
    out.append("| baseline retrieval outcome | n | baseline answer F1 | closed-book answer F1 | delta |")
    out.append("|---|---|---|---|---|")
    for label, rs in [("found both gold", hit), ("missed at least one", miss)]:
        if not rs:
            continue
        b = aggregate(rs)["f1"]
        c = sum(nc[r["id"]]["metrics"]["f1"] for r in rs) / len(rs)
        out.append(f"| {label} | {len(rs)} | {b:.3f} | {c:.3f} | {b - c:+.3f} |")
    out.append("")
    n_beat = sum(1 for r in base if nc[r["id"]]["metrics"]["f1"] > r["metrics"]["f1"])
    out.append(
        f"Closed-book scores higher than the retrieval baseline on {n_beat}/{len(base)} questions "
        f"({n_beat / len(base):.1%}). Successful retrieval is worth a large positive margin; "
        f"failed retrieval supplies wrong context that overrides correct parametric answers.\n"
    )
    out.append(
        "Answer EM/F1 are inflated equally across all conditions, so relative comparisons hold "
        "but absolute values would not transfer to unseen data. Supporting-fact and joint metrics "
        "are unaffected, since sentence numbering exists only in the prompt and cannot be "
        "recalled from training. Joint F1 is therefore the more reliable metric here.\n"
    )


def section_diagnostics(results: dict[str, list[dict]], out: list[str]) -> None:
    out.append("## Parse failures and citation validity\n")
    out.append(
        "Reported separately from accuracy, since a parse failure and an accuracy drop are "
        "indistinguishable once aggregated.\n"
    )
    out.append("| method | parse failures | rate | questions with invalid citations | mean invalid per question |")
    out.append("|---|---|---|---|---|")
    for method in METHOD_ORDER:
        if method not in results:
            continue
        rs = results[method]
        n = len(rs)
        failures = sum(1 for r in rs if not r.get("parse_ok", True))
        invalid_q = sum(1 for r in rs if r.get("n_invalid_citations", 0) > 0)
        mean_invalid = sum(r.get("n_invalid_citations", 0) for r in rs) / n
        out.append(
            f"| {METHOD_LABELS[method].replace(chr(10), ' ')} | {failures} | {failures / n:.1%} | "
            f"{invalid_q} | {mean_invalid:.3f} |"
        )
    out.append("")


def section_error_candidates(results: dict[str, list[dict]], out: list[str], k: int = 15) -> list[dict]:
    """Pull questions where iterative failed despite the gold paragraphs being available."""
    if "iterative" not in results:
        return []
    out.append("## Error analysis candidates\n")
    out.append(
        "In the distractor setting the gold paragraphs are always among the 10 candidates, so "
        "every failure is one of retrieval, decomposition or synthesis rather than availability. "
        "Listed below are questions where iterative scored zero answer F1, sorted so cases with "
        "successful retrieval come first.\n"
    )
    failures = [r for r in results["iterative"] if r["metrics"]["f1"] == 0.0]
    failures.sort(key=lambda r: (-r["retrieval_recall"]["n_gold_found"], r["id"]))
    picked = failures[:k]

    out.append(
        f"Total iterative failures (answer F1 = 0): {len(failures)}/{len(results['iterative'])}. "
        f"Of those, {sum(1 for r in failures if r['retrieval_recall']['both_gold'])} had both "
        f"gold paragraphs successfully retrieved, making them synthesis rather than retrieval "
        f"failures.\n"
    )
    for i, r in enumerate(picked, 1):
        out.append(f"{i}. `{r['id']}` ({r['type']}, {r['retrieval_recall']['n_gold_found']}/2 gold retrieved, stop: `{r['stop_reason']}`)")
        out.append(f"- Q: {r['question']}")
        for j, sq in enumerate(r.get("sub_questions", []), 1):
            out.append(f"- sub-q {j}: {sq}")
        out.append(f"- gold: `{r['gold_answer']}`  |  predicted: `{r['pred_answer']}`")
        out.append(f"- retrieved: {r['retrieved_titles']}")
        out.append(f"- gold paragraphs: {r['gold_titles']}")
        out.append("")
    return picked


# --------------------------------------------------------------------- charts


def make_charts(results: dict[str, list[dict]], n: int) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    os.makedirs(FIGURES_DIR, exist_ok=True)
    written = []
    methods = [m for m in METHOD_ORDER if m in results]
    colors = {
        "nocontext": "#9aa0a6",
        "baseline": "#4285f4",
        "top6": "#a142f4",
        "iterative": "#0f9d58",
        "gold": "#f4b400",
    }

    # ---- Chart 1: answer F1 by question type across methods
    fig, ax = plt.subplots(figsize=(11, 6))
    groups = ["all", "bridge", "comparison"]
    width = 0.8 / len(methods)
    xs = range(len(groups))

    for i, method in enumerate(methods):
        values = []
        for group in groups:
            rs = results[method] if group == "all" else subset(results[method], type=group)
            values.append(aggregate(rs)["f1"])
        offsets = [x + i * width - 0.4 + width / 2 for x in xs]
        bars = ax.bar(offsets, values, width, label=METHOD_LABELS[method].replace("\n", " "),
                      color=colors.get(method), edgecolor="white", linewidth=0.6)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(list(xs))
    ax.set_xticklabels([g.capitalize() for g in groups])
    ax.set_ylabel("Answer F1")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Answer F1 by question type (HotpotQA distractor, first {n} validation questions)")
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "answer_f1_by_type.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    # ---- Chart 2: retrieval recall comparison
    retrieval_methods = [m for m in methods if m != "nocontext"]
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [METHOD_LABELS[m].replace("\n", " ") for m in retrieval_methods]
    both, one, none = [], [], []
    for method in retrieval_methods:
        rs = results[method]
        counts = Counter(r["retrieval_recall"]["n_gold_found"] for r in rs)
        total = len(rs)
        both.append(100 * counts[2] / total)
        one.append(100 * counts[1] / total)
        none.append(100 * counts[0] / total)

    ax.bar(labels, both, label="Both gold paragraphs", color="#0f9d58")
    ax.bar(labels, one, bottom=both, label="One gold paragraph", color="#f4b400")
    ax.bar(labels, none, bottom=[b + o for b, o in zip(both, one)], label="Neither", color="#db4437")

    for i, value in enumerate(both):
        ax.text(i, value / 2, f"{value:.0f}%", ha="center", va="center",
                color="white", fontweight="bold", fontsize=11)

    ax.set_ylabel("Share of questions (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Retrieval recall: did the gold paragraphs reach the model? (n={n})")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "retrieval_recall.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    return written


# ----------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze multi-hop RAG results")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--error-candidates", type=int, default=15)
    args = parser.parse_args()

    results = load_results(args.n)

    out: list[str] = []
    out.append(f"# Results: multi-hop RAG with query decomposition (n={args.n})\n")
    first = next(iter(results.values()))
    out.append(
        f"HotpotQA `distractor` / `validation`, first {args.n} questions, fixed order. "
        f"Model `{first[0].get('model')}`, prompt version `{first[0].get('prompt_version')}`, "
        f"embeddings `all-MiniLM-L6-v2`.\n"
    )
    type_counts = Counter(r["type"] for r in first)
    out.append(
        f"Sample composition: "
        + ", ".join(f"{v} {k} ({v / len(first):.1%})" for k, v in type_counts.most_common())
        + ".\n"
    )

    section_headline(results, out)
    section_by_type(results, out)
    section_retrieval(results, out)
    section_context_budget(results, out)
    section_contamination(results, out)
    section_level(results, out)
    section_diagnostics(results, out)
    candidates = section_error_candidates(results, out, args.error_candidates)

    charts = make_charts(results, args.n)
    if charts:
        out.append("## Charts\n")
        for path in charts:
            rel = os.path.relpath(path, ROOT)
            out.append(f"![{os.path.basename(path)}]({rel})\n")

    report = "\n".join(out)
    report_path = os.path.join(RESULTS_DIR, f"analysis_n{args.n}.md")
    with open(report_path, "w") as fh:
        fh.write(report)

    if candidates:
        with open(os.path.join(RESULTS_DIR, f"error_candidates_n{args.n}.json"), "w") as fh:
            json.dump(candidates, fh, indent=2)

    print(report)
    print()
    print(f"Wrote {os.path.relpath(report_path, ROOT)}")
    for path in charts:
        print(f"Wrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
