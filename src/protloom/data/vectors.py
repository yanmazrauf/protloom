"""Protein embedding validation and exact cosine search with FAISS.

Vectors are L2-normalized float32 and searched with ``IndexFlatIP`` (exact inner product,
i.e. cosine). Row ``i`` of the index corresponds to ``protein_ids[i]``.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

EMBEDDING_DIM = 1024


class InvalidVectorError(ValueError):
    pass


def normalize_vectors(vectors: np.ndarray, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Validate shape/finiteness/nonzero norm and return L2-normalized float32 rows."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != dim:
        raise InvalidVectorError(f"Expected vectors of dimension {dim}, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise InvalidVectorError("Vectors contain non-finite values")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise InvalidVectorError("Vectors with zero norm cannot be normalized")
    return np.ascontiguousarray(array / norms, dtype=np.float32)


def build_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


@dataclass
class Neighbors:
    """Search results for a batch of queries; padded with ``-1`` / ``nan``."""

    rows: np.ndarray  # (n_queries, k) int64
    similarities: np.ndarray  # (n_queries, k) float32


class VectorIndex:
    def __init__(self, index: faiss.Index, protein_ids: np.ndarray) -> None:
        if index.ntotal != len(protein_ids):
            raise InvalidVectorError("Index size does not match the protein ID mapping")
        self.index = index
        self.protein_ids = protein_ids
        self.dim = index.d

    @classmethod
    def load(cls, index_path: Path, ids_path: Path) -> VectorIndex:
        return cls(faiss.read_index(str(index_path)), np.load(ids_path))

    def __len__(self) -> int:
        return self.index.ntotal

    def vectors(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.index.reconstruct_batch(rows)

    def search(
        self,
        queries: np.ndarray,
        k: int,
        exclude: Sequence[Collection[int]] | None = None,
    ) -> Neighbors:
        """Exact top-``k`` search, removing per-query excluded rows.

        ``exclude[i]`` lists rows that must not be returned for query ``i`` (the query
        itself, identical sequences, the protein under evaluation). Over-fetches by the
        largest exclusion size so that ``k`` eligible rows are returned when available.
        """
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        n = queries.shape[0]
        exclude = exclude or [()] * n
        extra = max((len(e) for e in exclude), default=0)
        fetch = min(len(self), k + extra)
        rows = np.full((n, k), -1, dtype=np.int64)
        sims = np.full((n, k), np.nan, dtype=np.float32)
        if n == 0 or fetch == 0:
            return Neighbors(rows, sims)
        found_sims, found_rows = self.index.search(queries, fetch)
        for i in range(n):
            blocked = exclude[i]
            keep = [j for j, r in enumerate(found_rows[i]) if r >= 0 and r not in blocked][:k]
            rows[i, : len(keep)] = found_rows[i, keep]
            sims[i, : len(keep)] = found_sims[i, keep]
        return Neighbors(rows, sims)
