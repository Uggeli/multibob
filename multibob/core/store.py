"""
Vector store for context memories.
Thin wrapper around FAISS - stores embeddings, retrieves by cosine similarity.
"""

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


class VectorStore:
    """Simple vector store backed by FAISS."""

    def __init__(self, dim: int):
        self.dim = dim
        if faiss is None:
            raise ImportError("pip install faiss-cpu")
        # Normalized vectors + inner product = cosine similarity
        self.index = faiss.IndexFlatIP(dim)
        self.embeddings: list[np.ndarray] = []

    @property
    def size(self) -> int:
        return self.index.ntotal

    def write(self, vectors: np.ndarray) -> None:
        """Store normalized vectors. Shape: (n, dim)."""
        assert vectors.ndim == 2 and vectors.shape[1] == self.dim
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normed = (vectors / norms).astype(np.float32)
        self.index.add(normed)
        self.embeddings.extend(normed)

    def query(self, vectors: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Retrieve top-k by cosine similarity.

        Returns:
            similarities: (n, k) cosine similarities
            indices: (n, k) indices into store
            retrieved: (n, k, dim) the actual vectors
        """
        if self.size == 0:
            n = vectors.shape[0]
            return (
                np.zeros((n, 0), dtype=np.float32),
                np.zeros((n, 0), dtype=np.int64),
                np.zeros((n, 0, self.dim), dtype=np.float32),
            )

        k = min(k, self.size)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        normed = (vectors / norms).astype(np.float32)

        similarities, indices = self.index.search(normed, k)

        all_emb = np.array(self.embeddings)
        # FAISS returns -1 for missing neighbors — zero those out
        valid = indices >= 0
        safe_idx = np.clip(indices, 0, len(all_emb) - 1)
        retrieved = all_emb[safe_idx.flatten()].reshape(vectors.shape[0], k, self.dim)
        retrieved[~valid] = 0.0

        return similarities, indices, retrieved

    def clear(self) -> None:
        self.index.reset()
        self.embeddings.clear()
