"""Official HotpotQA metrics.

Ported from hotpot_evaluate_v1.py. verify_metrics.py re-derives these from gold
data before any experiment runs, since an error here is silent.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Iterable, Sequence

YES_NO_NOANSWER = {"yes", "no", "noanswer"}


def normalize_answer(s: str) -> str:
    """SQuAD-style normalization: lowercase, strip punctuation and articles."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def answer_prf(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    """Token-level F1/precision/recall over normalized answers.

    Many HotpotQA comparison questions have `yes` or `no` as the gold answer.
    If either side is yes/no/noanswer and the two do not match exactly, the
    official scorer returns zero instead of computing token overlap, which
    prevents answers like "yes, they are" from earning partial credit against a
    gold of "yes".
    """
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    zero = (0.0, 0.0, 0.0)

    if normalized_prediction in YES_NO_NOANSWER and normalized_prediction != normalized_ground_truth:
        return zero
    if normalized_ground_truth in YES_NO_NOANSWER and normalized_prediction != normalized_ground_truth:
        return zero

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def _as_pair_set(facts: Iterable[Sequence[Any]]) -> set[tuple[str, int]]:
    return {(str(t), int(i)) for t, i in facts}


def sp_prf(
    prediction: Iterable[Sequence[Any]], gold: Iterable[Sequence[Any]]
) -> tuple[float, float, float, float]:
    """Supporting-fact EM/precision/recall/F1 over (title, sent_id) sets."""
    pred_set = _as_pair_set(prediction)
    gold_set = _as_pair_set(gold)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    em = 1.0 if (fp + fn) == 0 else 0.0
    return em, precision, recall, f1


def joint_metrics(
    answer_em: float,
    answer_precision: float,
    answer_recall: float,
    sp_em: float,
    sp_precision: float,
    sp_recall: float,
) -> tuple[float, float, float, float]:
    """Joint EM/precision/recall/F1 - the product form used by the official scorer."""
    joint_precision = answer_precision * sp_precision
    joint_recall = answer_recall * sp_recall
    if joint_precision + joint_recall > 0:
        joint_f1 = (2 * joint_precision * joint_recall) / (joint_precision + joint_recall)
    else:
        joint_f1 = 0.0
    joint_em = answer_em * sp_em
    return joint_em, joint_precision, joint_recall, joint_f1


def score_prediction(
    pred_answer: str,
    pred_sp: Iterable[Sequence[Any]],
    gold_answer: str,
    gold_sp: Iterable[Sequence[Any]],
) -> dict[str, float]:
    """Full metric bundle for one question."""
    em = exact_match_score(pred_answer, gold_answer)
    f1, precision, recall = answer_prf(pred_answer, gold_answer)
    sp_em, sp_precision, sp_recall, sp_f1 = sp_prf(pred_sp, gold_sp)
    joint_em, joint_precision, joint_recall, joint_f1 = joint_metrics(
        em, precision, recall, sp_em, sp_precision, sp_recall
    )
    return {
        "em": em,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "sp_em": sp_em,
        "sp_f1": sp_f1,
        "sp_precision": sp_precision,
        "sp_recall": sp_recall,
        "joint_em": joint_em,
        "joint_f1": joint_f1,
        "joint_precision": joint_precision,
        "joint_recall": joint_recall,
    }


METRIC_KEYS = [
    "em",
    "f1",
    "precision",
    "recall",
    "sp_em",
    "sp_f1",
    "sp_precision",
    "sp_recall",
    "joint_em",
    "joint_f1",
    "joint_precision",
    "joint_recall",
]


def aggregate(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Mean of each metric over a set of per-question records."""
    if not records:
        return {k: 0.0 for k in METRIC_KEYS}
    return {
        k: sum(r["metrics"][k] for r in records) / len(records) for k in METRIC_KEYS
    }
