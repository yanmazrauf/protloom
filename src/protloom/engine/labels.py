"""Positive–unlabeled label policy and label-derived statistics with exclusions.

Reference labels are ``POSITIVE`` (propagated policy positives), ``UNLABELED`` (absence
of an annotation, *not* a verified negative) or ``EXPLICIT_NOT``. ``EXPLICIT_NOT`` pairs
are abstained from by default: they are neither positives nor provisional negatives,
because NOT is context-dependent (isoform, extension, evidence conflicts).

A provisional negative is an unlabeled pair whose protein has at least one policy
positive in the same aspect (so it has been studied in that aspect), is not excluded and
carries no NOT on the term or an ancestor. Only selected provisional negatives become
``0`` in the binary context; their provenance stays outside ``X``.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np
import scipy.sparse as sp

from protloom.ontology import Ontology


class Label(IntEnum):
    UNLABELED = 0
    POSITIVE = 1
    EXPLICIT_NOT = 2


def pair_values(matrix: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Vectorized ``matrix[rows[i], cols[i]] != 0`` lookups."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    if rows.size == 0:
        return np.zeros(0, dtype=bool)
    return np.asarray(matrix[rows, cols]).ravel() != 0


def explicit_not(
    negated: sp.csr_matrix,
    term_ids: np.ndarray,
    ontology: Ontology,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    """True where the protein has a NOT annotation on the term or one of its ancestors
    (NOT propagates downward to descendants)."""
    out = np.zeros(len(rows), dtype=bool)
    has_not = np.flatnonzero(negated.getnnz(axis=1) > 0)
    if has_not.size == 0:
        return out
    flagged = np.isin(rows, has_not)
    for i in np.flatnonzero(flagged):
        r = rows[i]
        nots = {
            str(term_ids[c]) for c in negated.indices[negated.indptr[r] : negated.indptr[r + 1]]
        }
        target = str(term_ids[cols[i]])
        out[i] = bool(nots & (ontology.ancestors(target) | {target}))
    return out


def pair_labels(
    propagated: sp.csr_matrix,
    negated: sp.csr_matrix,
    term_ids: np.ndarray,
    ontology: Ontology,
    rows: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    labels = np.where(pair_values(propagated, rows, cols), Label.POSITIVE, Label.UNLABELED)
    nots = explicit_not(negated, term_ids, ontology, rows, cols) & (labels != Label.POSITIVE)
    labels[nots] = Label.EXPLICIT_NOT
    return labels.astype(np.int8)


def excluded_counts(
    propagated: sp.csr_matrix, excluded: np.ndarray, cols: np.ndarray
) -> np.ndarray:
    """Number of excluded proteins positive for each column in ``cols``."""
    if excluded.size == 0 or cols.size == 0:
        return np.zeros(len(cols), dtype=np.int64)
    return np.asarray(propagated[excluded][:, cols].sum(axis=0)).ravel().astype(np.int64)


def cooccurrence(
    propagated_csc: sp.csc_matrix,
    given_cols: np.ndarray,
    target_cols: np.ndarray,
    excluded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Counts ``c[t, g] = |P_t ∩ P_g|`` and ``c[t] = |P_t|`` with excluded rows removed.

    Returns dense ``(len(given), len(target))`` and ``(len(given),)`` arrays.
    """
    given = propagated_csc[:, given_cols]
    target = propagated_csc[:, target_cols]
    joint = np.asarray((given.T @ target).todense(), dtype=np.int64)
    marginal = np.asarray(given.sum(axis=0)).ravel().astype(np.int64)
    if excluded.size:
        g_ex = given[excluded].toarray().astype(np.int64)
        t_ex = target[excluded].toarray().astype(np.int64)
        joint -= g_ex.T @ t_ex
        marginal -= g_ex.sum(axis=0)
    return joint, marginal


def conditional_probability(
    joint: np.ndarray, marginal: np.ndarray, prior: np.ndarray, alpha: float, min_support: int
) -> np.ndarray:
    """Smoothed ``P(g | t) = (c_tg + α p_g) / (c_t + α)``; ``nan`` where ``c_tg`` is below
    ``min_support`` (insufficient evidence rather than zero association)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        prob = (joint + alpha * prior[None, :]) / (marginal[:, None] + alpha)
    prob = prob.astype(np.float64)
    prob[joint < min_support] = np.nan
    return prob
