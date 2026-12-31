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
from scipy.linalg import solve_triangular

from protloom.config import WHITENING_RIDGE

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


@dataclass
class AnnotatedIndex:
    """Exact cosine search over annotated rows, in snapshot coordinates."""

    rows: np.ndarray
    index: faiss.IndexFlatIP

    @classmethod
    def build(cls, vectors: VectorIndex, mask: np.ndarray) -> AnnotatedIndex:
        rows = np.flatnonzero(mask)
        return cls(rows, build_index(vectors.vectors(rows)))

    def search(self, vector: np.ndarray, k: int, excluded: Collection[int]) -> Neighbors:
        fetch = min(k + len(excluded), len(self.rows))
        if not fetch:
            return Neighbors(self.rows[None, :0], np.empty((1, 0), dtype=np.float32))
        sims, indices = self.index.search(vector[None], fetch)
        rows = self.rows[indices[0]]
        keep = [i for i, row in enumerate(rows) if row not in excluded][:k]
        return Neighbors(rows[None, keep], sims[:, keep])


@dataclass
class WhitenedIndex:
    """Cosine search after regularized whitening of an eligible reference set."""

    rows: np.ndarray
    mean: np.ndarray
    cholesky: np.ndarray
    index: faiss.IndexFlatIP

    @classmethod
    def fit(cls, vectors: VectorIndex, rows: np.ndarray) -> WhitenedIndex:
        x = vectors.vectors(rows)
        mean = x.mean(axis=0)
        x -= mean
        covariance = (x.T @ x) / len(rows)
        covariance.flat[:: vectors.dim + 1] += WHITENING_RIDGE
        factor = np.linalg.cholesky(covariance)
        index = faiss.IndexFlatIP(vectors.dim)
        for start in range(0, len(rows), 4096):
            block = solve_triangular(factor, x[start : start + 4096].T, lower=True).T
            block = np.ascontiguousarray(block)
            faiss.normalize_L2(block)
            index.add(block)
        return cls(rows, mean, factor, index)

    def search(self, vector: np.ndarray, k: int) -> Neighbors:
        q = solve_triangular(self.cholesky, vector - self.mean, lower=True)
        q = np.ascontiguousarray(q[None], dtype=np.float32)
        faiss.normalize_L2(q)
        sims, indices = self.index.search(q, min(k, len(self.rows)))
        return Neighbors(self.rows[indices], np.clip(sims, -1, 1))
