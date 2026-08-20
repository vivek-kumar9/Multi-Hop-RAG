"""Metric validation. Run before any experiment.

Three checks:
  1. Gold answers and gold supporting facts fed back as predictions -> every metric 1.0
  2. Empty predictions -> every metric 0.0
  3. Yes/no answers -> F1 forced to 0 rather than given partial credit

Check 3 needs care. Predicting "yes" against a gold of "no" scores 0 under plain
token overlap too, since the token sets are disjoint, so that case alone proves
nothing. Verbose forms such as "yes, they are" against gold "yes" are what leak
credit through the shared token, so every case is scored both with and without
the special case.
"""

from __future__ import annotations

import sys
from collections import Counter

from src import metrics
from src.dataset import load_examples

PASS = "PASS"
FAIL = "FAIL"


def _f1_without_yesno_trap(prediction: str, ground_truth: str) -> float:
    """Deliberately-wrong F1: plain token overlap, no yes/no special-case.

    Exists only to demonstrate what the official special-case prevents.
    """
    pred_tokens = metrics.normalize_answer(prediction).split()
    gold_tokens = metrics.normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def main() -> int:
    failures: list[str] = []
    examples = load_examples(200)

    print("=" * 78)
    print("METRIC VERIFICATION")
    print("=" * 78)

    # ---------------------------------------------------------------- check 1
    print()
    print("CHECK 1 - Gold predictions must score exactly 1.0 on every metric")
    print("-" * 78)
    worst: dict[str, float] = {k: 1.0 for k in metrics.METRIC_KEYS}
    n_perfect = 0
    for ex in examples:
        scores = metrics.score_prediction(
            pred_answer=ex["answer"],
            pred_sp=ex["supporting_facts"],
            gold_answer=ex["answer"],
            gold_sp=ex["supporting_facts"],
        )
        if all(abs(v - 1.0) < 1e-12 for v in scores.values()):
            n_perfect += 1
        for k, v in scores.items():
            worst[k] = min(worst[k], v)

    print(f"  scored all {len(examples)} examples against themselves")
    print(f"  examples perfect on all 12 metrics : {n_perfect}/{len(examples)}")
    print(f"  {'metric':<18} {'min over sample':>14}   status")
    for k in metrics.METRIC_KEYS:
        ok = abs(worst[k] - 1.0) < 1e-12
        print(f"  {k:<18} {worst[k]:>14.6f}   {PASS if ok else FAIL}")
        if not ok:
            failures.append(f"check1: {k} min={worst[k]} (expected 1.0)")

    # ---------------------------------------------------------------- check 2
    print()
    print("CHECK 2 - Empty predictions must score exactly 0.0 on every metric")
    print("-" * 78)
    highest: dict[str, float] = {k: 0.0 for k in metrics.METRIC_KEYS}
    n_zero = 0
    for ex in examples:
        scores = metrics.score_prediction(
            pred_answer="",
            pred_sp=[],
            gold_answer=ex["answer"],
            gold_sp=ex["supporting_facts"],
        )
        if all(abs(v) < 1e-12 for v in scores.values()):
            n_zero += 1
        for k, v in scores.items():
            highest[k] = max(highest[k], v)

    print(f"  scored all {len(examples)} examples with an empty answer and empty SP list")
    print(f"  examples zero on all 12 metrics    : {n_zero}/{len(examples)}")
    print(f"  {'metric':<18} {'max over sample':>14}   status")
    for k in metrics.METRIC_KEYS:
        ok = abs(highest[k]) < 1e-12
        print(f"  {k:<18} {highest[k]:>14.6f}   {PASS if ok else FAIL}")
        if not ok:
            failures.append(f"check2: {k} max={highest[k]} (expected 0.0)")

    # ---------------------------------------------------------------- check 3
    print()
    print("CHECK 3 - The yes/no trap: F1 forced to 0, not partial credit")
    print("-" * 78)
    print(f"  {'prediction':<26} {'gold':<8} {'naive F1':>9} {'official F1':>12}  expect  status")

    yesno_cases = [
        # (prediction, gold, expected_official_f1, note)
        ("yes", "no", 0.0),
        ("no", "yes", 0.0),
        ("yes", "yes", 1.0),
        ("no", "no", 1.0),
        # These are the ones that expose a missing special-case:
        ("yes, they are", "yes", 0.0),
        ("yes", "yes, they are", 0.0),
        ("no, they are not", "no", 0.0),
        ("yes", "Scott Derrickson", 0.0),
        ("American", "yes", 0.0),
    ]

    leak_demonstrated = False
    for pred, gold, expected in yesno_cases:
        naive = _f1_without_yesno_trap(pred, gold)
        official, _, _ = metrics.answer_prf(pred, gold)
        ok = abs(official - expected) < 1e-12
        if naive > official + 1e-12:
            leak_demonstrated = True
        flag = "  <- naive leaks partial credit" if naive > official + 1e-12 else ""
        print(
            f"  {pred!r:<26} {gold!r:<8} {naive:>9.3f} {official:>12.3f}  {expected:>6.1f}  "
            f"{PASS if ok else FAIL}{flag}"
        )
        if not ok:
            failures.append(f"check3: f1({pred!r},{gold!r})={official} expected {expected}")

    if not leak_demonstrated:
        failures.append("check3: no case demonstrated the naive scorer leaking credit")
    print()
    print(
        "  The 'naive F1' column is a scorer with the yes/no special-case removed. Where it"
    )
    print(
        "  exceeds the official column, that gap is partial credit the special case removes."
    )

    # ---------------------------------------------- extra: real yes/no exposure
    n_yesno = sum(1 for ex in examples if metrics.normalize_answer(ex["answer"]) in metrics.YES_NO_NOANSWER)
    n_yesno_comp = sum(
        1
        for ex in examples
        if metrics.normalize_answer(ex["answer"]) in metrics.YES_NO_NOANSWER
        and ex["type"] == "comparison"
    )
    n_comp = sum(1 for ex in examples if ex["type"] == "comparison")
    print()
    print("  Exposure in this sample (why the trap matters here):")
    print(f"    questions with yes/no gold answers : {n_yesno}/{len(examples)}")
    print(
        f"    of which comparison-type           : {n_yesno_comp}/{n_comp} comparison questions "
        f"({100.0 * n_yesno_comp / n_comp:.0f}%)"
    )

    # ------------------------------------------------------- extra: SP set math
    print()
    print("CHECK 4 - Supporting-fact set arithmetic (partial / superset / disjoint)")
    print("-" * 78)
    gold_sp = [("A", 0), ("B", 1)]
    sp_cases = [
        ("exact match", [("A", 0), ("B", 1)], (1.0, 1.0, 1.0, 1.0)),
        ("one of two", [("A", 0)], (0.0, 1.0, 0.5, 2 / 3)),
        ("superset", [("A", 0), ("B", 1), ("C", 2)], (0.0, 2 / 3, 1.0, 0.8)),
        ("disjoint", [("C", 0)], (0.0, 0.0, 0.0, 0.0)),
        ("empty", [], (0.0, 0.0, 0.0, 0.0)),
        ("right title wrong sent", [("A", 1), ("B", 1)], (0.0, 0.5, 0.5, 0.5)),
        ("order swapped", [("B", 1), ("A", 0)], (1.0, 1.0, 1.0, 1.0)),
        ("duplicates collapse", [("A", 0), ("A", 0), ("B", 1)], (1.0, 1.0, 1.0, 1.0)),
    ]
    print(f"  {'case':<24} {'em':>6} {'prec':>6} {'rec':>6} {'f1':>6}   status")
    for name, pred, expected in sp_cases:
        got = metrics.sp_prf(pred, gold_sp)
        ok = all(abs(g - e) < 1e-9 for g, e in zip(got, expected))
        print(
            f"  {name:<24} {got[0]:>6.3f} {got[1]:>6.3f} {got[2]:>6.3f} {got[3]:>6.3f}   "
            f"{PASS if ok else FAIL}"
        )
        if not ok:
            failures.append(f"check4: sp {name} got {got} expected {expected}")

    # ------------------------------------------------------- extra: joint math
    print()
    print("CHECK 5 - Joint metric composition")
    print("-" * 78)
    joint_cases = [
        ("perfect answer, half SP", 1.0, 1.0, 1.0, 0.0, 1.0, 0.5),
        ("half answer, perfect SP", 0.0, 0.5, 0.5, 1.0, 1.0, 1.0),
        ("perfect both", 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        ("zero answer, perfect SP", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
    ]
    print(f"  {'case':<26} {'j_em':>6} {'j_prec':>7} {'j_rec':>6} {'j_f1':>6}   status")
    for name, a_em, a_p, a_r, s_em, s_p, s_r in joint_cases:
        j_em, j_p, j_r, j_f1 = metrics.joint_metrics(a_em, a_p, a_r, s_em, s_p, s_r)
        expected_p = a_p * s_p
        expected_r = a_r * s_r
        expected_em = a_em * s_em
        ok = (
            abs(j_p - expected_p) < 1e-12
            and abs(j_r - expected_r) < 1e-12
            and abs(j_em - expected_em) < 1e-12
        )
        print(f"  {name:<26} {j_em:>6.3f} {j_p:>7.3f} {j_r:>6.3f} {j_f1:>6.3f}   {PASS if ok else FAIL}")
        if not ok:
            failures.append(f"check5: joint {name}")
    print()
    print("  Note: joint F1 is the harmonic mean of the PRODUCTS, not the product of F1s.")
    print("  'zero answer, perfect SP' correctly collapses to 0 - a right citation with a")
    print("  wrong answer earns nothing.")

    # ------------------------------------------------- extra: normalization
    print()
    print("CHECK 6 - Answer normalization (SQuAD-style)")
    print("-" * 78)
    norm_cases = [
        ("The Beatles", "beatles"),
        ("a movie.", "movie"),
        ("  Multiple   spaces  ", "multiple spaces"),
        ("An Apple, Inc.", "apple inc"),
        ("YES", "yes"),
        ("U.S.A.", "usa"),
    ]
    print(f"  {'input':<24} {'normalized':<20} {'expected':<20} status")
    for raw, expected in norm_cases:
        got = metrics.normalize_answer(raw)
        ok = got == expected
        print(f"  {raw!r:<24} {got!r:<20} {expected!r:<20} {PASS if ok else FAIL}")
        if not ok:
            failures.append(f"check6: normalize({raw!r})={got!r} expected {expected!r}")

    # ------------------------------------------------------------------ result
    print()
    print("=" * 78)
    if failures:
        print(f"RESULT: {FAIL} - {len(failures)} failing assertion(s)")
        for f in failures:
            print(f"  - {f}")
        print("=" * 78)
        return 1
    print(f"RESULT: {PASS} - all metric checks passed.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
