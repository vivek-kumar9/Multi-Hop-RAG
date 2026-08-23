"""Dense retrieval over the 10 candidate paragraphs.

Retrieval is a 10x384 matrix and a dot product, so no index is used.

Paragraph embeddings are cached by question ID: the baseline and iterative runs
both need them, and the iterative run needs them once per hop.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Sequence

import numpy as np

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PARA_CACHE_PATH = os.path.join(_ROOT, "cache", "paragraph_embeddings.npz")


def paragraph_text(paragraph: dict[str, Any]) -> str:
    """Concatenate a paragraph's sentences into one string for embedding.

    Titles are excluded. In HotpotQA the first sentence of a paragraph usually
    states the title entity anyway ("Scott Derrickson (born ...) is an American
    director"), so the title adds little over sentence 0.
    """
    return " ".join(s.strip() for s in paragraph["sentences"])


class Retriever:
    """Cosine-similarity retriever with a disk-backed paragraph-embedding cache."""

    def __init__(self, cache_path: str = _PARA_CACHE_PATH, device: str | None = None):
        self._model = None
        self._model_lock = threading.Lock()
        self._device = device
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._para_cache: dict[str, np.ndarray] = {}
        self._query_cache: dict[str, np.ndarray] = {}
        self._dirty = False
        self._load_cache()

    # ------------------------------------------------------------------ model
    @property
    def model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(EMBED_MODEL, device=self._device)
        return self._model

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    # ------------------------------------------------------------------ cache
    def _load_cache(self) -> None:
        if os.path.exists(self._cache_path):
            try:
                with np.load(self._cache_path) as data:
                    self._para_cache = {k: data[k] for k in data.files}
            except (OSError, ValueError):
                self._para_cache = {}

    def save_cache(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            os.makedirs(os.path.dirname(self._cache_path), exist_ok=True)
            # np.savez_compressed appends '.npz' unless the name already ends in it,
            # so the temp name must too or the file lands somewhere unexpected.
            tmp = f"{self._cache_path}.tmp.npz"
            np.savez_compressed(tmp, **self._para_cache)
            os.replace(tmp, self._cache_path)
            self._dirty = False

    # -------------------------------------------------------------- embedding
    def paragraph_embeddings(self, example: dict[str, Any]) -> np.ndarray:
        """(n_paragraphs, 384) L2-normalized embeddings, cached by question ID."""
        qid = example["id"]
        with self._lock:
            cached = self._para_cache.get(qid)
        if cached is not None and cached.shape[0] == len(example["paragraphs"]):
            return cached

        vectors = self._encode([paragraph_text(p) for p in example["paragraphs"]])
        with self._lock:
            self._para_cache[qid] = vectors
            self._dirty = True
        return vectors

    def query_embedding(self, query: str) -> np.ndarray:
        with self._lock:
            cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        vector = self._encode([query])[0]
        with self._lock:
            self._query_cache[query] = vector
        return vector

    def warm(self, examples: Sequence[dict[str, Any]], batch: int = 64) -> None:
        """Pre-embed all paragraphs for a set of examples in a few large batches."""
        pending = [ex for ex in examples if ex["id"] not in self._para_cache]
        if not pending:
            return
        flat_texts: list[str] = []
        spans: list[tuple[str, int, int]] = []
        for ex in pending:
            start = len(flat_texts)
            flat_texts.extend(paragraph_text(p) for p in ex["paragraphs"])
            spans.append((ex["id"], start, len(flat_texts)))

        vectors = self._encode(flat_texts)
        with self._lock:
            for qid, start, end in spans:
                self._para_cache[qid] = vectors[start:end]
            self._dirty = True
        self.save_cache()

    # -------------------------------------------------------------- retrieval
    def retrieve(
        self,
        example: dict[str, Any],
        query: str,
        k: int = 2,
        exclude_titles: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """Top-k paragraphs by cosine similarity to `query`.

        `exclude_titles` suppresses paragraphs accumulated in earlier hops so a
        later hop retrieves new material rather than repeating itself.
        """
        para_vectors = self.paragraph_embeddings(example)
        query_vector = self.query_embedding(query)
        scores = para_vectors @ query_vector  # both L2-normalized -> cosine

        excluded = set(exclude_titles)
        order = np.argsort(-scores)

        hits: list[dict[str, Any]] = []
        for idx in order:
            para = example["paragraphs"][int(idx)]
            if para["title"] in excluded:
                continue
            hits.append(
                {
                    "title": para["title"],
                    "sentences": para["sentences"],
                    "score": float(scores[int(idx)]),
                    "rank": len(hits),
                }
            )
            if len(hits) >= k:
                break
        return hits


def retrieval_recall(retrieved_titles: Sequence[str], gold_titles: Sequence[str]) -> dict[str, Any]:
    """Did retrieval surface the gold paragraphs? Logged separately from answer quality."""
    retrieved = set(retrieved_titles)
    gold = set(gold_titles)
    found = retrieved & gold
    return {
        "n_gold": len(gold),
        "n_gold_found": len(found),
        "both_gold": len(found) == len(gold),
        "any_gold": len(found) > 0,
        "gold_found": sorted(found),
        "gold_missed": sorted(gold - retrieved),
    }
