"""Retrieval helpers for the CloudIntel notebook."""

import numpy as np


def mmr_rerank(candidates, k=5, lambda_mult=0.7):
    """Select relevant, diverse chunks using maximal marginal relevance."""
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1.")
    if not candidates or k <= 0:
        return []

    relevance = np.asarray([item["similarity"] for item in candidates])
    vectors = np.asarray([item["embedding"] for item in candidates], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)

    first = int(np.argmax(relevance))
    selected = [first]
    available = np.ones(len(candidates), dtype=bool)
    available[first] = False
    redundancy = vectors @ vectors[first]

    while len(selected) < min(k, len(candidates)):
        scores = lambda_mult * relevance - (1 - lambda_mult) * redundancy
        index = int(np.argmax(np.where(available, scores, -np.inf)))
        selected.append(index)
        available[index] = False
        redundancy = np.maximum(redundancy, vectors @ vectors[index])

    return [candidates[index] for index in selected]
