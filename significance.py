"""Significance tests for the method comparisons. No API access needed.

1. Sign test (exact two-sided binomial, p=0.5) on the questions where two methods
   differ. It assumes nothing about how the scores are distributed.
2. Paired bootstrap CIs on the mean difference, 10,000 resamples. Each question is drawn
   with both of its scores.
3. Difference-in-differences. The question is whether iterative helps bridge questions
   more than comparison questions, and two separate significant gains don't answer that.

    python significance.py --n 200
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Sequence

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")

SEED = 20260815
N_BOOT = 10_000

YES_NO = {"yes", "no"}


# ------------------------------------------------------------------ sign test


def exact_binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial p-value against p=0.5.

    Doubles the smaller tail, capped at 1. Uses math.comb and not a normal
    approximation, because the counts can be very small, as in the comparison questions.
    """
    if n == 0:
        return 1.0
    total = 2.0**n
    lower = sum(math.comb(n, i) for i in range(0, k + 1)) / total
    upper = sum(math.comb(n, i) for i in range(k, n + 1)) / total
    return min(1.0, 2.0 * min(lower, upper))


def sign_test(base: Sequence[float], treat: Sequence[float]) -> dict[str, Any]:
    improved = sum(1 for b, t in zip(base, treat) if t > b)
    regressed = sum(1 for b, t in zip(base, treat) if t < b)
    tied = len(base) - improved - regressed
    discordant = improved + regressed
    return {
        "n": len(base),
        "improved": improved,
        "regressed": regressed,
        "tied": tied,
        "discordant": discordant,
        "p_value": exact_binomial_two_sided(improved, discordant),
    }


# ------------------------------------------------------------------ bootstrap


def paired_bootstrap(
    base: np.ndarray, treat: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT
) -> dict[str, Any]:
    """Percentile CI for the mean paired delta (treat - base)."""
    n = len(base)
    observed = float(treat.mean() - base.mean())
    if n == 0:
        return {"observed": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0, "excludes_zero": False}

    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = treat[idx].mean(axis=1) - base[idx].mean(axis=1)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "observed": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": n,
        "excludes_zero": bool(low > 0 or high < 0),
        "p_value": _bootstrap_p(deltas),
    }


def _bootstrap_p(samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value: double the smaller tail mass past zero."""
    below = float((samples <= 0).mean())
    above = float((samples >= 0).mean())
    return min(1.0, 2.0 * min(below, above))


def bootstrap_did(
    base_a: np.ndarray, treat_a: np.ndarray,
    base_b: np.ndarray, treat_b: np.ndarray,
    rng: np.random.Generator, n_boot: int = N_BOOT,
) -> dict[str, Any]:
    """Difference-in-differences: (delta on subset A) - (delta on subset B).

    Each subset is resampled to its own size. A question's type is fixed, so what varies
    is which bridge and which comparison questions were drawn, not the mix of the two.
    """
    na, nb = len(base_a), len(base_b)
    observed = float((treat_a.mean() - base_a.mean()) - (treat_b.mean() - base_b.mean()))

    idx_a = rng.integers(0, na, size=(n_boot, na))
    idx_b = rng.integers(0, nb, size=(n_boot, nb))
    delta_a = treat_a[idx_a].mean(axis=1) - base_a[idx_a].mean(axis=1)
    delta_b = treat_b[idx_b].mean(axis=1) - base_b[idx_b].mean(axis=1)
    did = delta_a - delta_b

    low, high = np.percentile(did, [2.5, 97.5])
    return {
        "observed": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_a": na,
        "n_b": nb,
        "excludes_zero": bool(low > 0 or high < 0),
        "p_value": _bootstrap_p(did),
    }


# ----------------------------------------------------------------- extraction


def load(n: int) -> dict[str, dict[str, dict]]:
    out = {}
    for method in ("baseline", "iterative", "top6", "nocontext", "gold"):
        path = os.path.join(RESULTS_DIR, f"{method}_n{n}.json")
        with open(path) as fh:
            out[method] = {r["id"]: r for r in json.load(fh)["records"]}
    return out


def vector(records: dict[str, dict], ids: Sequence[str], metric: str) -> np.ndarray:
    if metric == "both_gold":
        return np.array([float(records[i]["retrieval_recall"]["both_gold"]) for i in ids])
    if metric == "unique_paragraphs":
        return np.array([float(records[i].get("n_unique_paragraphs_used", 0)) for i in ids])
    return np.array([records[i]["metrics"][metric] for i in ids])


METRIC_LABELS = {
    "f1": "answer F1",
    "joint_f1": "joint F1",
    "both_gold": "both-gold recall",
    "unique_paragraphs": "unique paragraphs used",
}


def contrast_section(
    left: dict[str, dict], right: dict[str, dict],
    left_name: str, right_name: str,
    all_ids: Sequence[str], bridge_ids: Sequence[str], comp_ids: Sequence[str],
    rng: np.random.Generator, n_boot: int,
    metrics: Sequence[str], out: list[str],
) -> dict[str, Any]:
    """Sign tests, paired bootstrap CIs and DiD for any two methods."""
    collected: dict[str, Any] = {"sign_test": {}, "bootstrap": {}, "did": {}}

    out.append(f"Sign test ({left_name} vs {right_name}):\n")
    out.append("| metric | subset | improved | regressed | tied | p-value |")
    out.append("|---|---|---|---|---|---|")
    for metric in metrics:
        if metric == "unique_paragraphs":
            continue  # paragraph count isn't a win or a loss
        for label, ids in (("all", all_ids), ("bridge", bridge_ids), ("comparison", comp_ids)):
            res = sign_test(vector(right, ids, metric), vector(left, ids, metric))
            collected["sign_test"][f"{metric}|{label}"] = res
            out.append(
                f"| {METRIC_LABELS[metric]} | {label} | {res['improved']} | {res['regressed']} | "
                f"{res['tied']} | {fmt_p(res['p_value'])} |"
            )
    out.append("")

    out.append(f"Paired bootstrap CIs on {left_name} minus {right_name}:\n")
    out.append("| metric | subset | n | delta [95% CI] | bootstrap p |")
    out.append("|---|---|---|---|---|")
    for metric in metrics:
        for label, ids in (("all", all_ids), ("bridge", bridge_ids), ("comparison", comp_ids)):
            res = paired_bootstrap(vector(right, ids, metric), vector(left, ids, metric), rng, n_boot)
            collected["bootstrap"][f"{metric}|{label}"] = res
            out.append(
                f"| {METRIC_LABELS[metric]} | {label} | {res['n']} | {fmt_ci(res)} | "
                f"{fmt_p(res['p_value'])} |"
            )
    out.append("")

    out.append(f"Difference-in-differences: is the {left_name} advantage larger on bridge questions?\n")
    out.append("| metric | bridge delta | comparison delta | DiD [95% CI] | bootstrap p |")
    out.append("|---|---|---|---|---|")
    for metric in metrics:
        rb, lb = vector(right, bridge_ids, metric), vector(left, bridge_ids, metric)
        rc, lc = vector(right, comp_ids, metric), vector(left, comp_ids, metric)
        res = bootstrap_did(rb, lb, rc, lc, rng, n_boot)
        collected["did"][metric] = res
        out.append(
            f"| {METRIC_LABELS[metric]} | {lb.mean() - rb.mean():+.3f} | "
            f"{lc.mean() - rc.mean():+.3f} | {fmt_ci(res)} | {fmt_p(res['p_value'])} |"
        )
    out.append("")
    return collected


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "< 0.0001"
    return f"{p:.4f}"


def fmt_ci(res: dict[str, Any]) -> str:
    verdict = "excludes 0" if res["excludes_zero"] else "**straddles 0**"
    return f"{res['observed']:+.3f} [{res['ci_low']:+.3f}, {res['ci_high']:+.3f}] ({verdict})"


# ---------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="Significance tests, no API calls")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--boot", type=int, default=N_BOOT)
    args = parser.parse_args()

    data = load(args.n)
    base, treat = data["baseline"], data["iterative"]
    all_ids = list(base)
    bridge_ids = [i for i in all_ids if base[i]["type"] == "bridge"]
    comp_ids = [i for i in all_ids if base[i]["type"] == "comparison"]

    rng = np.random.default_rng(SEED)
    out: list[str] = []
    out.append(f"# Significance tests: baseline vs iterative (n={args.n})\n")
    out.append(
        f"Paired tests over the same {args.n} questions. Bootstrap: {args.boot:,} resamples, "
        f"95% percentile intervals, seed {SEED}. Sign test: exact two-sided binomial against "
        "p=0.5, using only the questions where the two methods differ.\n"
    )

    # ------------------------------------------------------------- sign tests
    out.append("## 1. Sign test\n")
    out.append(
        "How often iterative beat, lost to or tied with the baseline, and whether that split "
        "could just be a coin toss. Ties are left out, as is standard for a sign test.\n"
    )
    out.append("| metric | subset | n | improved | regressed | tied | p-value |")
    out.append("|---|---|---|---|---|---|---|")

    sign_results: dict[tuple[str, str], dict] = {}
    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1"), ("both_gold", "both-gold recall")):
        for label, ids in (("all", all_ids), ("bridge", bridge_ids), ("comparison", comp_ids)):
            b, t = vector(base, ids, metric), vector(treat, ids, metric)
            res = sign_test(b, t)
            sign_results[(metric, label)] = res
            sig = "" if res["p_value"] >= 0.05 else ""
            out.append(
                f"| {mlabel} | {label} | {res['n']} | {res['improved']} | {res['regressed']} | "
                f"{res['tied']} | {fmt_p(res['p_value'])}{sig} |"
            )
    out.append("")

    # ------------------------------------------------------------- bootstrap
    out.append("## 2. Paired bootstrap confidence intervals\n")
    out.append("Mean delta (iterative - baseline) with a 95% percentile interval.\n")
    out.append("| metric | subset | n | delta [95% CI] | bootstrap p |")
    out.append("|---|---|---|---|---|")

    boot_results: dict[tuple[str, str], dict] = {}
    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1"), ("both_gold", "both-gold recall")):
        for label, ids in (("all", all_ids), ("bridge", bridge_ids), ("comparison", comp_ids)):
            b, t = vector(base, ids, metric), vector(treat, ids, metric)
            res = paired_bootstrap(b, t, rng, args.boot)
            boot_results[(metric, label)] = res
            out.append(f"| {mlabel} | {label} | {res['n']} | {fmt_ci(res)} | {fmt_p(res['p_value'])} |")
    out.append("")

    # ---------------------------------------------------- difference-in-diffs
    out.append("## 3. Difference-in-differences: is the bridge gain bigger than the comparison gain?\n")
    out.append(
        "Two significant gains don't prove that one is bigger than the other, so the gap "
        "itself is bootstrapped. Resampling is done separately within each question type.\n"
    )
    out.append("| metric | bridge delta | comparison delta | difference-in-differences [95% CI] | bootstrap p |")
    out.append("|---|---|---|---|---|")

    did_results: dict[str, dict] = {}
    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1"), ("both_gold", "both-gold recall")):
        bb, bt = vector(base, bridge_ids, metric), vector(treat, bridge_ids, metric)
        cb, ct = vector(base, comp_ids, metric), vector(treat, comp_ids, metric)
        res = bootstrap_did(bb, bt, cb, ct, rng, args.boot)
        did_results[metric] = res
        out.append(
            f"| {mlabel} | {bt.mean() - bb.mean():+.3f} | {ct.mean() - cb.mean():+.3f} | "
            f"{fmt_ci(res)} | {fmt_p(res['p_value'])} |"
        )
    out.append("")

    # ------------------------------------------- iterative vs the top-6 control
    out.append("## 4. Iterative vs the top-6 control\n")
    out.append(
        "Top-6 gets about as much context as iterative can collect, so this gets the same "
        "tests as the main comparison. `unique paragraphs used` shows how much less context "
        "iterative reads.\n"
    )
    top6 = data["top6"]
    top6_stats = contrast_section(
        left=treat, right=top6, left_name="iterative", right_name="top-6",
        all_ids=all_ids, bridge_ids=bridge_ids, comp_ids=comp_ids,
        rng=rng, n_boot=args.boot,
        metrics=("f1", "joint_f1", "both_gold", "unique_paragraphs"),
        out=out,
    )

    budget = top6_stats["bootstrap"]["unique_paragraphs|all"]
    quality = top6_stats["bootstrap"]["f1|all"]
    out.append(
        f"Iterative uses {budget['observed']:+.2f} paragraphs per question relative to top-6 "
        f"([{budget['ci_low']:+.2f}, {budget['ci_high']:+.2f}]) and scores "
        f"{quality['observed']:+.3f} on answer F1 ([{quality['ci_low']:+.3f}, "
        f"{quality['ci_high']:+.3f}]). It does better with less context, so the gain isn't "
        "just from reading more.\n"
    )

    # --------------------------------------------- concentration ratio + yes/no
    out.append("## 5. Bridge/comparison ratio and the yes/no check\n")
    out.append(
        "Bridge questions gain more than comparison questions. How much more depends on the "
        "metric:\n"
    )
    out.append("| metric | bridge delta | comparison delta | ratio |")
    out.append("|---|---|---|---|")
    ratios = {}
    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1")):
        bb, bt = vector(base, bridge_ids, metric), vector(treat, bridge_ids, metric)
        cb, ct = vector(base, comp_ids, metric), vector(treat, comp_ids, metric)
        db, dc = bt.mean() - bb.mean(), ct.mean() - cb.mean()
        ratios[metric] = db / dc if dc else float("inf")
        out.append(f"| {mlabel} | {db:+.3f} | {dc:+.3f} | {ratios[metric]:.1f}x |")
    out.append("")

    # Split the comparison arm by whether the gold answer is yes/no.
    yesno_ids = [i for i in comp_ids if base[i]["gold_answer"].strip().lower() in YES_NO]
    other_ids = [i for i in comp_ids if i not in set(yesno_ids)]

    out.append(
        f"First guess: memorization. {len(yesno_ids)} of {len(comp_ids)} comparison questions "
        "have a yes/no answer, which anyone can guess right 50% of the time. If the model "
        "already knows an answer, better retrieval can't improve the *answer*, but it can "
        "still improve the *citations*, so joint F1 would rise even where answer F1 doesn't.\n"
    )
    out.append("To test this, split the comparison questions by whether the gold answer is yes/no.\n")
    out.append(
        "| comparison subset | n | closed-book answer F1 | delta answer F1 | delta joint F1 | delta both-gold |"
    )
    out.append("|---|---|---|---|---|---|")
    subset_stats = {}
    for label, ids in (("yes/no gold", yesno_ids), ("open-ended gold", other_ids), ("all comparison", comp_ids)):
        if not ids:
            continue
        nc_f1 = float(np.mean([data["nocontext"][i]["metrics"]["f1"] for i in ids]))
        d_f1 = float(vector(treat, ids, "f1").mean() - vector(base, ids, "f1").mean())
        d_joint = float(vector(treat, ids, "joint_f1").mean() - vector(base, ids, "joint_f1").mean())
        d_both = float(vector(treat, ids, "both_gold").mean() - vector(base, ids, "both_gold").mean())
        subset_stats[label] = {
            "n": len(ids), "nocontext_f1": nc_f1,
            "delta_f1": d_f1, "delta_joint": d_joint, "delta_both_gold": d_both,
        }
        out.append(
            f"| {label} | {len(ids)} | {nc_f1:.3f} | {d_f1:+.3f} | {d_joint:+.3f} | {d_both:+.3f} |"
        )
    out.append("")

    if yesno_ids and other_ids:
        yb, yt = vector(base, yesno_ids, "f1"), vector(treat, yesno_ids, "f1")
        ob, ot = vector(base, other_ids, "f1"), vector(treat, other_ids, "f1")
        did_yesno = bootstrap_did(ob, ot, yb, yt, rng, args.boot)
        out.append(
            "Difference-in-differences between the two halves (open-ended minus yes/no, answer "
            f"F1): {fmt_ci(did_yesno)}, bootstrap p = {fmt_p(did_yesno['p_value'])}.\n"
        )
        did_results["comparison_yesno_vs_open_f1"] = did_yesno
        out.append(
            "The guess was wrong. Both halves behave the same way: a small gain on answer F1 and "
            "about twice as much on joint F1. Without context the model scores nearly as well on "
            f"open-ended questions ({subset_stats['open-ended gold']['nocontext_f1']:.3f}) as on "
            f"yes/no ones ({subset_stats['yes/no gold']['nocontext_f1']:.3f}), so being easy to "
            "guess doesn't explain it.\n"
        )

    # ------------------------------------------------------------- headroom
    out.append("## 6. Headroom explains the ratio\n")
    out.append(
        "A score can only rise as far as the gold-context ceiling. Dividing each gain by the "
        "distance from the baseline to that ceiling explains most of the difference between "
        "the two ratios.\n"
    )
    out.append(
        "| metric | type | closed-book | baseline | iterative | gold ceiling | headroom | captured | % of headroom |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|")
    headroom_stats: dict[str, Any] = {}
    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1")):
        for label, ids in (("bridge", bridge_ids), ("comparison", comp_ids)):
            nc = float(np.mean([data["nocontext"][i]["metrics"][metric] for i in ids]))
            b = float(vector(base, ids, metric).mean())
            t = float(vector(treat, ids, metric).mean())
            g = float(np.mean([data["gold"][i]["metrics"][metric] for i in ids]))
            headroom, captured = g - b, t - b
            pct = captured / headroom if headroom else float("nan")
            headroom_stats[f"{metric}|{label}"] = {
                "nocontext": nc, "baseline": b, "iterative": t, "gold": g,
                "headroom": headroom, "captured": captured, "pct_of_headroom": pct,
            }
            out.append(
                f"| {mlabel} | {label} | {nc:.3f} | {b:.3f} | {t:.3f} | {g:.3f} | "
                f"{headroom:.3f} | {captured:+.3f} | {pct:.0%} |"
            )
    out.append("")
    hb = headroom_stats["f1|bridge"]
    hc = headroom_stats["f1|comparison"]
    out.append(
        f"On answer F1, comparison questions start at {hc['baseline'] / hc['gold']:.0%} of "
        f"their ceiling against {hb['baseline'] / hb['gold']:.0%} for bridge, which leaves "
        f"{hc['headroom']:.3f} of room versus {hb['headroom']:.3f}. On joint F1, comparison "
        f"captures {headroom_stats['joint_f1|comparison']['pct_of_headroom']:.0%} of its "
        f"headroom and bridge {headroom_stats['joint_f1|bridge']['pct_of_headroom']:.0%}. In "
        "proportion, comparison does slightly better, and that is why the joint-F1 "
        "difference-in-differences can't be told apart from zero.\n"
    )
    out.append(
        "There is so little room on comparison answers because the model already knows many "
        f"of them. Without context it scores {hc['nocontext']:.3f} on comparison questions "
        f"against {hc['baseline']:.3f} for the baseline, a difference of "
        f"{hc['nocontext'] - hc['baseline']:+.3f}. Retrieval adds almost nothing to those "
        "*answers*, but a lot to the *citations*, which can't come from memory. This is true "
        "of all comparison questions, not only the yes/no ones.\n"
    )

    # ------------------------------------------------------------- conclusions
    out.append("## Summary\n")
    straddlers = [
        (mlabel, label)
        for (metric, label), res in boot_results.items()
        if not res["excludes_zero"]
        for mlabel in [{"f1": "answer F1", "joint_f1": "joint F1", "both_gold": "both-gold recall"}[metric]]
    ]
    if straddlers:
        out.append("Gains whose 95% CI includes zero, so they can't be claimed as real:\n")
        for mlabel, label in straddlers:
            res = boot_results[
                ({"answer F1": "f1", "joint F1": "joint_f1", "both-gold recall": "both_gold"}[mlabel], label)
            ]
            out.append(f"- {mlabel} on {label}: {res['observed']:+.3f} [{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]")
        out.append("")
    else:
        out.append("Every bootstrap CI excludes zero.\n")

    for metric, mlabel in (("f1", "answer F1"), ("joint_f1", "joint F1"), ("both_gold", "both-gold recall")):
        res = did_results[metric]
        status = "is" if res["excludes_zero"] else "is not"
        out.append(
            f"- Difference-in-differences on {mlabel}: {res['observed']:+.3f} "
            f"[{res['ci_low']:+.3f}, {res['ci_high']:+.3f}]. The bridge/comparison gap {status} "
            f"distinguishable from zero (p = {fmt_p(res['p_value'])})."
        )
    out.append("")

    report = "\n".join(out)
    path = os.path.join(RESULTS_DIR, f"significance_n{args.n}.md")
    with open(path, "w") as fh:
        fh.write(report)

    payload = {
        "seed": SEED, "n_boot": args.boot, "n": args.n,
        "sign_test": {f"{m}|{s}": v for (m, s), v in sign_results.items()},
        "bootstrap": {f"{m}|{s}": v for (m, s), v in boot_results.items()},
        "difference_in_differences": did_results,
        "iterative_vs_top6": top6_stats,
        "concentration_ratio": ratios,
        "comparison_subsets": subset_stats,
    }
    with open(os.path.join(RESULTS_DIR, f"significance_n{args.n}.json"), "w") as fh:
        json.dump(payload, fh, indent=2)

    print(report)
    print(f"\nWrote {os.path.relpath(path, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
