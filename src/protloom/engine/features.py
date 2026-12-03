"""Typed, ordered feature schema for protein–GO rows.

Context rows and query rows go through :func:`pair_features` with identical inputs and
the same column order. A row's own label never enters ``X``: every count-derived
statistic about the target term is computed with the row's protein (and the excluded
query/evaluated proteins) removed, and visible knowledge is supplied by the caller after
target-entailing annotations have been hidden (see ``engine.knowledge``).

Missing signals are ``nan`` plus an explicit flag; they are never imputed with an
arbitrary score here (TabICL's preprocessing handles ``nan`` internally).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from protloom.engine.labels import cooccurrence

if TYPE_CHECKING:
    from protloom.engine.knowledge import VisibleKnowledge
    from protloom.engine.request import RequestState
    from protloom.ontology import Aspect

FEATURE_VERSION = "pair-features-v1"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def descriptor_names(pca_components: int) -> list[str]:
    return [
        "log_length",
        *(f"aa_{a}" for a in AMINO_ACIDS),
        *(f"pca_{i}" for i in range(pca_components)),
    ]


PAIR_FEATURE_NAMES = [
    # neighborhood (eligible neighbors of the row's protein, self/duplicates excluded)
    "nbr_best_cos",
    "nbr_mean_cos",
    "nbr_support",  # similarity-weighted fraction of neighbors positive for the term
    "nbr_count_frac",
    "nbr_max_pos_cos",
    # function (target term, leave-out statistics)
    "proto_cos",
    "proto_support_log",
    "term_count_log",
    "term_ic",
    "term_depth",
    # existing visible knowledge
    "vis_count_aspect_log",
    "vis_count_other_log",
    "vis_max_ic_norm",
    "evidence_reliability",
    "cooc_max",
    "cooc_mean",
    "refines_visible",
    "depth_proximity",
    # missingness flags
    "miss_visible_aspect",
    "miss_neighbors",
    "miss_prototype",
    "miss_cooc",
]


def feature_names(pca_components: int) -> list[str]:
    return descriptor_names(pca_components) + PAIR_FEATURE_NAMES


def fit_pca(vectors: np.ndarray, components: int) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised PCA on reference embeddings (covariance eigendecomposition).

    Returns ``(mean (d,), components (c, d))`` with a deterministic sign convention.
    """
    mean = vectors.mean(axis=0, dtype=np.float64)
    if components == 0:
        return mean.astype(np.float32), np.zeros((0, vectors.shape[1]), dtype=np.float32)
    cov = np.zeros((vectors.shape[1], vectors.shape[1]), dtype=np.float64)
    for start in range(0, vectors.shape[0], 65536):
        block = vectors[start : start + 65536].astype(np.float64) - mean
        cov += block.T @ block
    cov /= max(vectors.shape[0] - 1, 1)
    values, vecs = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1][:components]
    comps = vecs[:, order].T
    signs = np.sign(comps[np.arange(comps.shape[0]), np.abs(comps).argmax(axis=1)])
    comps *= signs[:, None]
    return mean.astype(np.float32), comps.astype(np.float32)


def protein_descriptors(
    sequences: Sequence[str],
    vectors: np.ndarray,
    pca_mean: np.ndarray,
    pca_components: np.ndarray,
) -> np.ndarray:
    """Per-protein static features: log length, amino-acid composition, PCA projection."""
    lookup = np.full(256, -1, dtype=np.int64)
    for i, aa in enumerate(AMINO_ACIDS):
        lookup[ord(aa)] = i
    out = np.zeros((len(sequences), 21 + pca_components.shape[0]), dtype=np.float32)
    for row, seq in enumerate(sequences):
        codes = lookup[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
        codes = codes[codes >= 0]
        out[row, 0] = np.log(len(seq))
        if codes.size:
            out[row, 1:21] = np.bincount(codes, minlength=20) / codes.size
    if pca_components.shape[0]:
        for start in range(0, len(vectors), 32768):
            block = slice(start, start + 32768)
            out[block, 21:] = (vectors[block] - pca_mean) @ pca_components.T
    return out


@dataclass
class PairInputs:
    """Row-aligned inputs for :func:`pair_features` (``n`` rows).

    Every array is computed by the engine under the leave-out rules described in the
    module docstring; this function only assembles and transforms them.
    """

    descriptors: np.ndarray  # (n, n_descriptors)
    nbr_best_cos: np.ndarray
    nbr_mean_cos: np.ndarray
    nbr_support: np.ndarray
    nbr_count_frac: np.ndarray
    nbr_max_pos_cos: np.ndarray
    proto_cos: np.ndarray  # nan if no eligible prototype
    proto_support: np.ndarray
    term_count: np.ndarray
    term_ic: np.ndarray
    term_depth: np.ndarray
    vis_count_aspect: np.ndarray
    vis_count_other: np.ndarray
    vis_max_ic_norm: np.ndarray
    evidence_reliability: np.ndarray
    cooc_max: np.ndarray  # nan if undefined
    cooc_mean: np.ndarray
    refines_visible: np.ndarray
    depth_proximity: np.ndarray  # nan if no visible term in aspect


def pair_features(inputs: PairInputs) -> np.ndarray:
    n = inputs.descriptors.shape[0]
    columns = [
        inputs.nbr_best_cos,
        inputs.nbr_mean_cos,
        inputs.nbr_support,
        inputs.nbr_count_frac,
        inputs.nbr_max_pos_cos,
        inputs.proto_cos,
        np.log1p(np.maximum(inputs.proto_support, 0)),
        np.log1p(np.maximum(inputs.term_count, 0)),
        inputs.term_ic,
        inputs.term_depth,
        np.log1p(inputs.vis_count_aspect),
        np.log1p(inputs.vis_count_other),
        inputs.vis_max_ic_norm,
        inputs.evidence_reliability,
        inputs.cooc_max,
        inputs.cooc_mean,
        inputs.refines_visible,
        inputs.depth_proximity,
        (inputs.vis_count_aspect == 0).astype(np.float64),
        (~np.isfinite(inputs.nbr_best_cos)).astype(np.float64),
        np.isnan(inputs.proto_cos).astype(np.float64),
        np.isnan(inputs.cooc_max).astype(np.float64),
    ]
    pair = np.column_stack([np.asarray(c, dtype=np.float64).reshape(n) for c in columns])
    out = np.hstack([inputs.descriptors.astype(np.float64), pair]).astype(np.float32)
    if np.isinf(out).any():
        raise ValueError("Feature matrix contains infinite values")
    return out


# --------------------------------------------------------------------------- engine side


def compute_pair_inputs(
    state: RequestState,
    aspect: Aspect,
    rows: np.ndarray,
    cols: np.ndarray,
    visible: list[VisibleKnowledge],
) -> PairInputs:
    """Leakage-safe inputs for reference rows (``rows >= 0``) and query rows (``-1``).

    For a reference row ``(p, g)`` every statistic about ``g`` excludes ``p`` itself and
    the request's excluded rows, so the result is identical whether or not ``p`` is
    annotated with ``g`` (given the caller hid the target partition in ``visible``).
    """
    snap = state.snapshot
    cfg = state.method
    n = len(rows)
    is_query = rows < 0
    ref_rows = np.where(is_query, 0, rows)
    own = np.zeros(n, dtype=np.int64)
    if (~is_query).any():
        own[~is_query] = (
            np.asarray(snap.labels.propagated[rows[~is_query], cols[~is_query]])
            .ravel()
            .astype(np.int64)
        )

    descriptors = np.empty((n, snap.protein_features.shape[1]), dtype=np.float64)
    descriptors[is_query] = state.query_descriptor
    descriptors[~is_query] = snap.protein_features[rows[~is_query]]

    # Neighborhood
    nbr_best = np.full(n, np.nan)
    nbr_mean = np.full(n, np.nan)
    nbr_support = np.zeros(n)
    nbr_frac = np.zeros(n)
    nbr_max_pos = np.full(n, np.nan)
    neighbor_lists = state.neighbors_of(np.unique(rows[~is_query]))
    neighbor_lists[-1] = state.query_feature_neighbors()
    k = cfg.features.neighbor_feature_k
    for protein in np.unique(rows):
        idx = np.flatnonzero(rows == protein)
        nrows, nsims = neighbor_lists[int(protein)]
        if nrows.size == 0:
            continue
        nbr_best[idx] = nsims[0]
        nbr_mean[idx] = nsims.mean()
        labels = snap.labels.propagated[nrows][:, cols[idx]].toarray()  # (k', m)
        weights = np.maximum(nsims, 0.0)
        wsum = weights.sum()
        if wsum > 0:
            nbr_support[idx] = (weights @ labels) / wsum
        nbr_frac[idx] = labels.sum(axis=0) / k
        masked = np.where(labels > 0, nsims[:, None], -np.inf).max(axis=0)
        nbr_max_pos[idx] = np.where(np.isfinite(masked), masked, np.nan)

    # Function statistics (leave-out)
    unique_cols, inverse = np.unique(cols, return_inverse=True)
    sums, support, _ = state.prototype_view(unique_cols)
    vectors = np.where(
        is_query[:, None], state.query_vector[None, :], snap.vectors.vectors(ref_rows)
    ).astype(np.float64)
    dots = np.einsum("ij,ij->i", vectors, sums[inverse])
    norms2 = np.einsum("ij,ij->i", sums, sums)[inverse]
    loo_support = support[inverse] - own
    loo_norm2 = norms2 - 2 * own * dots + own
    proto_ok = (loo_support >= cfg.candidates.min_prototype_support) & (loo_norm2 > 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        proto_cos = np.where(proto_ok, (dots - own) / np.sqrt(np.maximum(loo_norm2, 1e-12)), np.nan)
    term_count = state.term_counts(unique_cols)[inverse] - own
    total = state.annotated_total(aspect) - np.where(
        is_query, 0, snap.aspect_annotated[aspect][ref_rows].astype(np.int64)
    )
    term_ic = -np.log2((term_count + 1) / (total + 1))
    term_depth = np.asarray(
        [snap.ontology.depth.get(str(snap.term_ids[c]), np.nan) for c in cols], dtype=np.float64
    )

    # Visible knowledge
    ic_max = max(snap.manifest.calibration.information_content_max[aspect], 1e-6)
    vis_aspect = np.asarray([len(v.leaves[aspect]) for v in visible], dtype=np.float64)
    vis_other = np.asarray([v.other_count(aspect) for v in visible], dtype=np.float64)
    vis_max_ic = np.zeros(n)
    reliability = np.asarray([v.reliability for v in visible], dtype=np.float64)
    refines = np.zeros(n)
    proximity = np.full(n, np.nan)
    depth = snap.ontology.depth
    for i, vis in enumerate(visible):
        visible_cols = [snap.term_col[t] for t in vis.closure[aspect] if t in snap.term_col]
        if visible_cols:
            vis_max_ic[i] = snap.term_ic[visible_cols].max() / ic_max
        target = str(snap.term_ids[cols[i]])
        target_anc = snap.ontology.ancestors(target) | {target}
        refines[i] = float(bool(vis.closure[aspect] & target_anc))
        d_target = depth.get(target, 0)
        if vis.leaves[aspect] and d_target > 0:
            best = 0
            for leaf in vis.leaves[aspect]:
                common = target_anc & (snap.ontology.ancestors(leaf) | {leaf})
                best = max(best, max((depth.get(c, 0) for c in common), default=0))
            proximity[i] = best / d_target

    # Co-occurrence with informative visible terms (leave-out)
    cooc_max = np.full(n, np.nan)
    cooc_mean = np.full(n, np.nan)
    per_row_terms = [state.informative_visible_terms(v, 20) for v in visible]
    union = sorted({t for terms in per_row_terms for t in terms})
    if union:
        given = np.asarray([snap.term_col[t] for t in union], dtype=np.int64)
        joint, marginal = cooccurrence(
            snap.labels.propagated_csc, given, unique_cols, state.excluded
        )
        position = {t: i for i, t in enumerate(union)}
        prior = term_count / np.maximum(total, 1)
        alpha = cfg.candidates.cooccurrence_smoothing
        for i, terms in enumerate(per_row_terms):
            if not terms:
                continue
            t_idx = np.asarray([position[t] for t in terms])
            if is_query[i]:
                own_t = np.zeros(len(t_idx))
            else:
                own_t = np.asarray(snap.labels.propagated[rows[i], given[t_idx]].toarray()).ravel()
            c_tg = joint[t_idx, inverse[i]] - own_t * own[i]
            c_t = marginal[t_idx] - own_t
            prob = (c_tg + alpha * prior[i]) / (c_t + alpha)
            prob = np.where(c_tg >= cfg.candidates.min_cooccurrence_support, prob, np.nan)
            if np.isfinite(prob).any():
                cooc_max[i] = np.nanmax(prob)
                cooc_mean[i] = np.nanmean(prob)

    return PairInputs(
        descriptors=descriptors,
        nbr_best_cos=nbr_best,
        nbr_mean_cos=nbr_mean,
        nbr_support=nbr_support,
        nbr_count_frac=nbr_frac,
        nbr_max_pos_cos=nbr_max_pos,
        proto_cos=proto_cos,
        proto_support=loo_support.astype(np.float64),
        term_count=term_count.astype(np.float64),
        term_ic=term_ic,
        term_depth=term_depth,
        vis_count_aspect=vis_aspect,
        vis_count_other=vis_other,
        vis_max_ic_norm=vis_max_ic,
        evidence_reliability=reliability,
        cooc_max=cooc_max,
        cooc_mean=cooc_mean,
        refines_visible=refines,
        depth_proximity=proximity,
    )
