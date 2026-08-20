"""HotpotQA loading, normalization and validation.

The HuggingFace schema is dict-of-lists. It is normalized once into a flat
format used everywhere downstream. Supporting facts are validated against the
paragraph text: an unresolvable (title, sent_id) means the indexing convention
is wrong and every supporting-fact score would be invalid.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from typing import Any

DATASET_NAME = "hotpotqa/hotpot_qa"
DATASET_CONFIG = "distractor"
DATASET_SPLIT = "validation"

_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache", "dataset_300.json"
)


class DatasetValidationError(AssertionError):
    """Raised when the normalized dataset violates a structural invariant."""


def normalize_example(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert one raw HF example into the flat working format."""
    titles = raw["context"]["title"]
    sentence_lists = raw["context"]["sentences"]

    paragraphs = [
        {"title": title, "sentences": list(sentences)}
        for title, sentences in zip(titles, sentence_lists)
    ]

    supporting_facts = [
        (title, int(sent_id))
        for title, sent_id in zip(
            raw["supporting_facts"]["title"], raw["supporting_facts"]["sent_id"]
        )
    ]

    return {
        "id": raw["id"],
        "question": raw["question"],
        "answer": raw["answer"],
        "type": raw["type"],
        "level": raw["level"],
        "paragraphs": paragraphs,
        "supporting_facts": supporting_facts,
    }


def gold_titles(example: dict[str, Any]) -> list[str]:
    """Titles of the paragraphs that contain supporting facts, in stable order."""
    seen: list[str] = []
    for title, _ in example["supporting_facts"]:
        if title not in seen:
            seen.append(title)
    return seen


def gold_paragraphs(example: dict[str, Any]) -> list[dict[str, Any]]:
    """The (usually 2) gold paragraphs for an example, in supporting-fact order."""
    wanted = gold_titles(example)
    by_title = {p["title"]: p for p in example["paragraphs"]}
    return [by_title[t] for t in wanted if t in by_title]


def validate(examples: list[dict[str, Any]], strict: bool = True) -> dict[str, Any]:
    """Check structural invariants. Returns a report; raises in strict mode."""
    report: dict[str, Any] = {
        "n": len(examples),
        "paragraph_counts": Counter(),
        "short_context": [],
        "over_ten_paragraphs": [],
        "unresolvable_supporting_facts": [],
        "gold_title_count": Counter(),
        "duplicate_titles": [],
    }

    for ex in examples:
        n_para = len(ex["paragraphs"])
        report["paragraph_counts"][n_para] += 1
        if n_para > 10:
            report["over_ten_paragraphs"].append((ex["id"], n_para))
        elif n_para != 10:
            # Genuine HotpotQA dev artifact: a handful of examples ship with an
            # incomplete distractor set. Not an indexing bug, so not fatal - but
            # retrieval is trivially easy on these, so they are reported.
            report["short_context"].append((ex["id"], n_para))

        titles = [p["title"] for p in ex["paragraphs"]]
        if len(set(titles)) != len(titles):
            report["duplicate_titles"].append(ex["id"])

        by_title = {p["title"]: p for p in ex["paragraphs"]}
        for title, sent_id in ex["supporting_facts"]:
            para = by_title.get(title)
            if para is None:
                report["unresolvable_supporting_facts"].append(
                    (ex["id"], title, sent_id, "title-not-in-paragraphs")
                )
            elif not (0 <= sent_id < len(para["sentences"])):
                report["unresolvable_supporting_facts"].append(
                    (ex["id"], title, sent_id, f"sent_id-out-of-range(len={len(para['sentences'])})")
                )

        report["gold_title_count"][len(gold_titles(ex))] += 1

    if strict:
        if report["over_ten_paragraphs"]:
            raise DatasetValidationError(
                f"{len(report['over_ten_paragraphs'])} examples have MORE than 10 paragraphs, "
                f"which the distractor setting never produces: {report['over_ten_paragraphs'][:5]}"
            )
        bad_gold = [c for c in report["gold_title_count"] if c != 2]
        if bad_gold:
            raise DatasetValidationError(
                f"Examples found whose supporting facts span {bad_gold} distinct paragraphs; "
                f"every HotpotQA question must have exactly 2 gold paragraphs."
            )
        if report["unresolvable_supporting_facts"]:
            raise DatasetValidationError(
                f"{len(report['unresolvable_supporting_facts'])} supporting facts do not "
                f"resolve to a real sentence. This means the indexing convention is wrong "
                f"and every supporting-fact score would be corrupt. "
                f"First few: {report['unresolvable_supporting_facts'][:5]}"
            )

    return report


def describe(examples: list[dict[str, Any]]) -> str:
    """Human-readable distribution of type and level."""
    type_counts = Counter(ex["type"] for ex in examples)
    level_counts = Counter(ex["level"] for ex in examples)
    cross = Counter((ex["type"], ex["level"]) for ex in examples)
    n = len(examples)

    lines = [f"Sample: {n} examples from {DATASET_NAME} [{DATASET_CONFIG}/{DATASET_SPLIT}]", ""]
    lines.append("type:")
    for k, v in sorted(type_counts.items()):
        lines.append(f"  {k:<12} {v:>4}  ({100.0 * v / n:.1f}%)")
    lines.append("level:")
    for k, v in sorted(level_counts.items()):
        lines.append(f"  {k:<12} {v:>4}  ({100.0 * v / n:.1f}%)")
    lines.append("type x level:")
    for (t, lv), v in sorted(cross.items()):
        lines.append(f"  {t:<12} {lv:<8} {v:>4}  ({100.0 * v / n:.1f}%)")
    return "\n".join(lines)


def load_examples(n: int = 300, use_cache: bool = True) -> list[dict[str, Any]]:
    """Load the first `n` validation examples, normalized and validated.

    Fixed slice, no shuffling, so every run is comparable. Cached on disk so the
    HF download is paid once.
    """
    if use_cache and os.path.exists(_CACHE_PATH):
        with open(_CACHE_PATH) as fh:
            cached = json.load(fh)
        if len(cached) >= n:
            examples = cached[:n]
            for ex in examples:
                ex["supporting_facts"] = [tuple(sf) for sf in ex["supporting_facts"]]
            validate(examples, strict=True)
            return examples

    from datasets import load_dataset  # imported lazily: heavy, and only needed on a miss

    fetch_n = max(n, 300)
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, split=f"{DATASET_SPLIT}[:{fetch_n}]")
    examples = [normalize_example(ds[i]) for i in range(len(ds))]
    validate(examples, strict=True)

    os.makedirs(os.path.dirname(_CACHE_PATH), exist_ok=True)
    with open(_CACHE_PATH, "w") as fh:
        json.dump(examples, fh)

    return examples[:n]


if __name__ == "__main__":
    examples = load_examples(300, use_cache=False)
    report = validate(examples, strict=False)

    print("=" * 70)
    print("DATASET LOADING AND VALIDATION")
    print("=" * 70)
    print()
    print(describe(examples))
    print()
    n_sf = sum(len(ex["supporting_facts"]) for ex in examples)
    print("Validation:")
    print(f"  paragraph-count distribution        : {dict(sorted(report['paragraph_counts'].items()))}")
    print(f"  examples with >10 paragraphs        : {len(report['over_ten_paragraphs'])}  (fatal if nonzero)")
    print(f"  total supporting facts checked      : {n_sf}")
    print(f"  unresolvable supporting facts       : {len(report['unresolvable_supporting_facts'])}  (fatal if nonzero)")
    print(f"  examples with duplicate para titles : {len(report['duplicate_titles'])}")
    print(f"  gold-paragraph count distribution   : {dict(report['gold_title_count'])}  (must be all 2)")
    if report["short_context"]:
        print()
        print(f"  NOTE: {len(report['short_context'])} examples ship with an incomplete distractor")
        print("        set (a real HotpotQA dev artifact, not an indexing bug). They are kept so")
        print("        the sample stays 'first 300, fixed', but retrieval is trivially easy on")
        print("        them and they are flagged in the results as `short_context`:")
        for ex_id, n_para in report["short_context"]:
            ex = next(e for e in examples if e["id"] == ex_id)
            print(f"          {ex_id}  {n_para:>2} paragraphs  [{ex['type']}]  {ex['question'][:58]}")
    print()

    ex = examples[0]
    print("-" * 70)
    print("Example 0 (normalized):")
    print(f"  id       : {ex['id']}")
    print(f"  question : {ex['question']}")
    print(f"  answer   : {ex['answer']}")
    print(f"  type     : {ex['type']}   level: {ex['level']}")
    print(f"  paragraphs ({len(ex['paragraphs'])}): {[p['title'] for p in ex['paragraphs']]}")
    print(f"  supporting_facts: {ex['supporting_facts']}")
    print(f"  gold titles     : {gold_titles(ex)}")
    for title, sent_id in ex["supporting_facts"]:
        para = next(p for p in ex["paragraphs"] if p["title"] == title)
        print(f"    ({title}, {sent_id}) -> {para['sentences'][sent_id].strip()[:90]}")
