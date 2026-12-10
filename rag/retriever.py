"""Steps 3, 4 & 5: embed documents, index them in FAISS, retrieve the top-k for a question."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import faiss
import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps a Sentence Transformers model and returns L2-normalised float32 vectors."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # imported lazily (slow import)

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


@dataclass
class RetrievedDoc:
    rank: int
    score: float  # cosine similarity, 1.0 = identical meaning
    doc: dict


class FaissRetriever:
    """Cosine-similarity search: vectors are normalised, so inner product == cosine."""

    def __init__(self, embedder: Embedder, documents: list[dict]):
        if not documents:
            raise ValueError("Cannot build an index with no documents.")
        self.embedder = embedder
        self.documents = documents
        vectors = embedder.encode([d["text"] for d in documents])
        self.dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)  # exact search; ideal for small datasets
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDoc]:
        q = self.embedder.encode([query])
        k = min(top_k, len(self.documents))
        scores, idxs = self.index.search(q, k)
        return [
            RetrievedDoc(rank=r + 1, score=float(s), doc=self.documents[i])
            for r, (s, i) in enumerate(zip(scores[0], idxs[0]))
            if i != -1
        ]
