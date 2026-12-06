"""Collect and label eligible reference pairs before context selection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from protloom.engine.candidates import Candidate
from protloom.engine.knowledge import _unit_hash
from protloom.engine.labels import Label, pair_labels
from protloom.engine.request import RequestState
from protloom.ontology import Aspect


class Pool(IntEnum):
    SEQUENCE = 0
    ANNOTATION = 1
    FUNCTION = 2


@dataclass
class RowPool:
    rows: np.ndarray  # reference vector rows
    cols: np.ndarray  # term columns
    pool: np.ndarray  # Pool codes (first pool that proposed the pair)
    label: np.ndarray  # Label codes

    memberships: np.ndarray  # bitmask of every source that proposed the pair

    def __len__(self) -> int:
        return len(self.rows)

    def subset(self, mask: np.ndarray) -> RowPool:
        return RowPool(
            self.rows[mask],
            self.cols[mask],
            self.pool[mask],
            self.label[mask],
            self.memberships[mask],
        )


def build_pools(
    state: RequestState, aspect: Aspect, candidates: list[Candidate], bag: int = 0
) -> RowPool:
    """Construct deduplicated, labeled reference pairs from the three pools."""
    snap = state.snapshot
    cfg = state.method.context
    seed = state.seed + 1000 * bag
    cand_cols = np.asarray([c.col for c in candidates], dtype=np.int64)
    annotated = snap.aspect_annotated[aspect]
    parts: list[tuple[np.ndarray, np.ndarray, Pool]] = []

    # sequence pool: query neighbors × candidates
    nbr = state.query_neighbors.rows[0]
    nbr = nbr[nbr >= 0]
    if nbr.size:
        parts.append((np.repeat(nbr, len(cand_cols)), np.tile(cand_cols, len(nbr)), Pool.SEQUENCE))

    # annotation pool: proteins sharing the query's most specific visible terms
    seeds = state.informative_visible_terms(state.knowledge, cfg.annotation_pool_terms)
    if seeds:
        csc = snap.labels.propagated_csc
        shared: dict[int, int] = {}
        for term in seeds:
            seed_col = snap.term_col[term]
            for r in csc.indices[csc.indptr[seed_col] : csc.indptr[seed_col + 1]]:
                if not state.is_excluded(int(r)):
                    shared[int(r)] = shared.get(int(r), 0) + 1
        ranked = sorted(shared, key=lambda r: (-shared[r], _unit_hash(seed, "ann", r)))
        prot = np.asarray(ranked[: cfg.annotation_pool_proteins], dtype=np.int64)
        if prot.size:
            parts.append(
                (np.repeat(prot, len(cand_cols)), np.tile(cand_cols, len(prot)), Pool.ANNOTATION)
            )

    # function pool: per-candidate positives (beyond nearest neighbors) and controlled
    # unlabeled proteins studied in the same aspect
    csc = snap.labels.propagated_csc
    near = set(nbr.tolist())
    studied = np.flatnonzero(annotated)
    for col in cand_cols:
        members = [
            int(r)
            for r in csc.indices[csc.indptr[col] : csc.indptr[col + 1]]
            if not state.is_excluded(int(r))
        ]
        members.sort(key=lambda r: (r in near, _unit_hash(seed, "pos", col, r)))
        pos = members[: cfg.function_pool_positives]
        member_set = set(members)
        unl: list[int] = []
        if cfg.function_pool_unlabeled and studied.size:
            order = sorted(
                range(min(len(studied), 4 * cfg.function_pool_unlabeled + len(member_set))),
                key=lambda i: _unit_hash(seed, "unl", col, i),
            )
            start = int(_unit_hash(seed, "offset", col) * len(studied))
            for i in order:
                r = int(studied[(start + i) % len(studied)])
                if r not in member_set and not state.is_excluded(r):
                    unl.append(r)
                if len(unl) >= cfg.function_pool_unlabeled:
                    break
        prot = np.asarray(pos + unl, dtype=np.int64)
        if prot.size:
            parts.append((prot, np.full(len(prot), col, dtype=np.int64), Pool.FUNCTION))

    if not parts:
        empty = np.zeros(0, dtype=np.int64)
        return RowPool(empty, empty, empty, empty.astype(np.int8), empty)
    rows = np.concatenate([p[0] for p in parts])
    cols = np.concatenate([p[1] for p in parts])
    pools = np.concatenate([np.full(len(p[0]), p[2], dtype=np.int64) for p in parts])
    keys = rows * (len(snap.term_ids) + 1) + cols
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    memberships = np.zeros(len(first), dtype=np.int64)
    np.bitwise_or.at(memberships, inverse, 1 << pools)
    original_order = np.argsort(first)
    memberships = memberships[original_order]
    first = first[original_order]
    rows, cols, pools = rows[first], cols[first], pools[first]
    labels = pair_labels(
        snap.labels.propagated, snap.labels.negated, snap.term_ids, snap.ontology, rows, cols
    )
    eligible = (labels == Label.POSITIVE) | ((labels == Label.UNLABELED) & annotated[rows])
    eligible &= ~np.isin(rows, state.excluded)
    if snap.taxonomy.available:
        eligible &= np.array(
            [
                state.taxon_decision(str(snap.term_ids[c]), snap.row_taxa[int(r)]) != "incompatible"
                for r, c in zip(rows, cols, strict=True)
            ],
            dtype=bool,
        )
    return RowPool(
        rows[eligible], cols[eligible], pools[eligible], labels[eligible], memberships[eligible]
    )
