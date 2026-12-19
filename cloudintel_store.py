"""Query the notebook's existing collection using its original search settings."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings

from cloudintel_config import COLLECTION, DATABASE
from cloudintel_retrieval import mmr_rerank


@dataclass(frozen=True)
class Search:
    k: int = 5
    fetch_k: int = 20
    strategy: str = "mmr"
    threshold: float = 0.40
    lambda_mult: float = 0.7
    category: str | None = None


def open_collection(path=DATABASE):
    if not (Path(path) / "chroma.sqlite3").is_file():
        raise FileNotFoundError("Index missing. Run python -m scripts.build_index.")
    db = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    collection = db.get_collection(COLLECTION, embedding_function=None)
    if not collection.count():
        raise ValueError("The index is empty. Build a complete index before searching.")
    return collection


def inventory(collection):
    rows = collection.get(include=["metadatas"])["metadatas"]
    parents = {row["doc_id"]: row for row in rows}
    return {
        "chunks": len(rows), "documents": len(parents),
        "words": sum(row["word_count"] for row in parents.values()),
        "sources": len({row["source"] for row in rows}),
        "categories": dict(sorted(Counter(row["category"] for row in rows).items())),
    }


def retrieve(question, collection, encoder, settings=Search()):
    if settings.strategy not in {"mmr", "similarity"} or settings.k < 1:
        raise ValueError("Choose similarity or MMR and a positive result count.")
    query = np.asarray(encoder.embed_query(question), dtype=np.float32)
    count = settings.k if settings.strategy == "similarity" else max(settings.fetch_k, settings.k)
    result = collection.query(
        query_embeddings=[query.tolist()], n_results=min(count, collection.count()),
        where={"category": settings.category} if settings.category else None,
        include=["documents", "metadatas", "embeddings", "distances"],
    )
    candidates = []
    for i, chunk_id in enumerate(result["ids"][0]):
        vector = result["embeddings"][0][i]
        candidates.append({
            "chunk_id": chunk_id, "content": result["documents"][0][i],
            "metadata": result["metadatas"][0][i], "embedding": vector,
            "distance": float(result["distances"][0][i]),
            "similarity": float(vector @ query),
        })
    candidates.sort(key=lambda item: item["similarity"], reverse=True)
    eligible = [item for item in candidates if item["similarity"] >= settings.threshold]
    if settings.strategy == "mmr":
        selected = mmr_rerank(eligible, settings.k, settings.lambda_mult)
    else:
        selected = eligible[:settings.k]
    return selected, candidates
