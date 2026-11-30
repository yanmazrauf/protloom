"""Single-centroid function prototypes with exact leave-out cosine.

A prototype for GO term ``g`` is the normalized centroid of the normalized embeddings of
proteins positive for ``g`` (propagated, under the evidence policy). We persist the
*unnormalized* sums and support counts so that any set of proteins (the evaluated
protein, the query, a reference row's own protein) can be removed exactly:

    cos_loo(v, g) = (S_g - Σ_x v_x) · v / ||S_g - Σ_x v_x||
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class Prototypes:
    term_index: np.ndarray  # (m,) label-column indices that have a prototype
    sums: np.ndarray  # (m, d) float32, unnormalized sums of member vectors
    support: np.ndarray  # (m,) int32 member counts

    def __post_init__(self) -> None:
        self._position = {int(t): i for i, t in enumerate(self.term_index)}

    def position(self, term_col: int) -> int | None:
        return self._position.get(int(term_col))


def build_prototypes(labels: sp.csr_matrix, vectors: np.ndarray, min_support: int) -> Prototypes:
    """Sum member vectors per term column; keep terms with ``support >= min_support``."""
    support = np.asarray(labels.sum(axis=0)).ravel().astype(np.int32)
    keep = np.flatnonzero(support >= min_support)
    sums = (labels[:, keep].T @ vectors).astype(np.float32)
    return Prototypes(
        term_index=keep.astype(np.int32), sums=np.asarray(sums), support=support[keep]
    )


def cosine_to_sums(vectors: np.ndarray, sums: np.ndarray) -> np.ndarray:
    """Cosine between each vector row and each (unnormalized) prototype sum; nan if empty."""
    norms = np.linalg.norm(sums, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (vectors.astype(np.float64) @ sums.T) / norms[None, :]
    cos[:, norms <= 1e-9] = np.nan
    return cos
