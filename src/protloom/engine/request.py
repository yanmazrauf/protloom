"""Per-request state pinned to one snapshot, with leave-out views of reference statistics.

``excluded`` holds every reference row that must be invisible for this request: the
query's own accession, proteins with an identical sequence, and in research mode the
evaluated protein under any identifier. Excluded rows never appear as neighbors, context
rows or contributors to prototypes, frequencies or co-occurrence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from protloom.config import (
    ANNOTATION_POWER,
    TRANSFER_TEMPERATURE,
    WHITENED_TEMPERATURE,
    MethodConfig,
)
from protloom.data.prototypes import cosine_to_sums
from protloom.data.snapshots import Snapshot
from protloom.data.vectors import AnnotatedIndex, Neighbors, WhitenedIndex
from protloom.engine.evidence import OptionalEvidence
from protloom.engine.knowledge import Category, VisibleKnowledge, simulated_visible
from protloom.engine.labels import excluded_counts
from protloom.ontology import ROOTS, Aspect


@dataclass
class RequestState:
    snapshot: Snapshot
    method: MethodConfig
    query_vector: np.ndarray  # (d,) normalized
    query_descriptor: np.ndarray  # (n_descriptors,)
    excluded: np.ndarray  # sorted unique int64 rows
    knowledge: VisibleKnowledge
    taxon_id: int | None = None
    query_not: frozenset[str] = frozenset()
    seed: int = 0
    optional: OptionalEvidence = field(default_factory=OptionalEvidence)
    candidate_origins: dict[str, list[str]] = field(default_factory=dict)
    query_row: int | None = None  # reference row of the query itself (structure lookup)
    _transfer_neighbors: dict[Aspect, Neighbors] = field(default_factory=dict, init=False)
    _neighbor_cache: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    _direct_cache: dict[int, list[str]] = field(default_factory=dict)
    _visible_cache: dict[tuple, VisibleKnowledge] = field(default_factory=dict)
    _aspect_cols: dict[Aspect, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._excluded_set = frozenset(int(r) for r in self.excluded)

    @cached_property
    def query_neighbors(self) -> Neighbors:
        k = self.method.candidates.neighbors
        return self.snapshot.vectors.search(self.query_vector[None, :], k, [self._excluded_set])

    # ---------------------------------------------------------------- optional evidence

    def structure_neighbors(self) -> tuple[np.ndarray, np.ndarray]:
        """Validated structural neighbors of the query (excluded rows removed); empty when
        the channel is off, unavailable or the query has no validated structure."""
        if not hasattr(self, "_structure"):
            empty = (np.zeros(0, dtype=np.int64), np.zeros(0))
            evidence = self.optional.structure
            if evidence is None or self.query_row is None:
                self._structure = empty
            else:
                self._structure = evidence.for_row(
                    self.query_row, self._excluded_set, self.method.structure.max_neighbors
                )
        return self._structure

    def structure_scores(self) -> dict[int, float]:
        rows, scores = self.structure_neighbors()
        return {int(r): float(s) for r, s in zip(rows, scores, strict=True)}

    def accessions(self, rows: np.ndarray) -> list[str]:
        records = self.snapshot.store.proteins_by_rows([int(r) for r in rows])
        return [records[int(r)].accession for r in rows]

    # ---------------------------------------------------------------- reference helpers

    def aspect_cols(self, aspect: Aspect) -> np.ndarray:
        if aspect not in self._aspect_cols:
            self._aspect_cols[aspect] = np.flatnonzero(self.snapshot.term_aspect == aspect)
        return self._aspect_cols[aspect]

    def neighbor_scores(self, aspect: Aspect, k: int) -> dict[str, float]:
        """Cosine-weighted votes over propagated labels after query exclusions."""
        rows = self.query_neighbors.rows[0][:k]
        valid = rows >= 0
        weights = np.maximum(self.query_neighbors.similarities[0][:k][valid], 0.0)
        return self._votes(aspect, rows[valid], weights)

    def _votes(self, aspect: Aspect, rows: np.ndarray, weights: np.ndarray) -> dict[str, float]:
        if not weights.size or weights.sum() <= 0:
            return {}
        snap = self.snapshot
        scores = np.asarray(snap.labels.propagated[rows].T @ weights).ravel()
        scores = np.clip(scores / weights.sum(), 0, 1)
        return {
            str(snap.term_ids[i]): float(scores[i])
            for i in np.flatnonzero(scores > 0)
            if snap.term_aspect[i] == aspect and str(snap.term_ids[i]) not in ROOTS
        }

    @cached_property
    def annotation_similarity(self) -> np.ndarray:
        """Information-weighted Jaccard overlap, with the query removed from counts."""
        snap = self.snapshot
        terms = [snap.term_col[t] for t in sorted(self.knowledge.terms()) if t in snap.term_col]
        if not terms:
            return np.zeros(len(snap.vectors))
        ic = snap.term_ic
        if self.excluded.size:
            ic = ic.copy()
            for aspect in Aspect:
                cols = self.aspect_cols(aspect)
                ic[cols] = np.log2(
                    (self.annotated_total(aspect) + 1) / (self.term_counts(cols) + 1)
                )
        labels = snap.labels.propagated
        shared = labels[:, terms] @ ic[terms]
        shared[self.excluded] = 0
        union = labels @ ic + ic[terms].sum() - shared
        return np.clip(shared / np.maximum(union, 1e-12), 0, 1)

    def transfer_neighbors(self, aspect: Aspect) -> Neighbors:
        if aspect in self._transfer_neighbors:
            return self._transfer_neighbors[aspect]
        snap = self.snapshot
        k = self.method.candidates.neighbors
        if self.knowledge.category(aspect) == Category.PK:
            key = ("annotated", aspect)
            index = snap.artifact_cache.get(key)
            if not isinstance(index, AnnotatedIndex):
                index = AnnotatedIndex.build(snap.vectors, snap.aspect_annotated[aspect])
                snap.artifact_cache[key] = index
            neighbors = index.search(self.query_vector, k, self._excluded_set)
        else:
            eligible = snap.aspect_annotated[aspect].copy()
            eligible[self.excluded] = False
            rows = np.flatnonzero(eligible)
            if len(rows) < 2:
                return self.query_neighbors
            key = ("whitened", aspect)
            index = snap.artifact_cache.get(key)
            if not isinstance(index, WhitenedIndex) or not np.array_equal(index.rows, rows):
                index = WhitenedIndex.fit(snap.vectors, rows)
                snap.artifact_cache[key] = index
            neighbors = index.search(self.query_vector, k)
            if not (neighbors.similarities > 0).any():
                return self.query_neighbors
        self._transfer_neighbors[aspect] = neighbors
        return neighbors

    def sequence_vote(
        self, aspect: Aspect, neighbors: Neighbors, temperature: float
    ) -> dict[str, float]:
        rows = neighbors.rows[0]
        sims = neighbors.similarities[0]
        keep = (rows >= 0) & (sims > 0) & self.snapshot.aspect_annotated[aspect][rows]
        if not keep.any():
            return {}
        weights = np.exp((sims[keep] - sims[keep].max()) / temperature)
        return self._votes(aspect, rows[keep], weights)

    def transfer(self, aspect: Aspect) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
        neighbors = self.transfer_neighbors(aspect)
        whitened = aspect in self._transfer_neighbors and not self.knowledge.closure[aspect]
        temp = WHITENED_TEMPERATURE if whitened else TRANSFER_TEMPERATURE
        sequence = self.sequence_vote(aspect, neighbors, temp)
        if self.knowledge.category(aspect) != Category.PK:
            return sequence, {}, np.empty(0, dtype=np.int64)
        annotation, matches = self.annotation_vote(aspect, power=ANNOTATION_POWER)
        return sequence, annotation, matches

    def annotation_vote(self, aspect: Aspect, *, power: int) -> tuple[dict[str, float], np.ndarray]:
        annotated = self.snapshot.aspect_annotated[aspect]
        similarity = self.annotation_similarity
        matches = np.flatnonzero(annotated & (similarity > 0))
        order = np.argsort(-similarity[matches], kind="stable")
        matches = matches[order[: self.method.candidates.neighbors]]
        return self._votes(aspect, matches, similarity[matches] ** power), matches

    def is_excluded(self, row: int) -> bool:
        return row in self._excluded_set

    def neighbors_of(self, rows: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Top-``neighbor_feature_k`` eligible neighbors of reference rows (self, identical
        sequences and excluded rows removed), cached for the request."""
        k = self.method.features.neighbor_feature_k
        missing = [int(r) for r in dict.fromkeys(rows.tolist()) if r not in self._neighbor_cache]
        if missing:
            snap = self.snapshot
            blocked = [
                self._excluded_set | {r} | set(snap.rows_with_sequence(snap.row_sequence_hash[r]))
                for r in missing
            ]
            found = snap.vectors.search(snap.vectors.vectors(np.asarray(missing)), k, blocked)
            for i, r in enumerate(missing):
                valid = found.rows[i] >= 0
                self._neighbor_cache[r] = (found.rows[i][valid], found.similarities[i][valid])
        return {int(r): self._neighbor_cache[int(r)] for r in rows}

    def query_feature_neighbors(self) -> tuple[np.ndarray, np.ndarray]:
        k = self.method.features.neighbor_feature_k
        valid = self.query_neighbors.rows[0] >= 0
        return self.query_neighbors.rows[0][valid][:k], self.query_neighbors.similarities[0][valid][
            :k
        ]

    def statistical_reference(self, context_rows: np.ndarray) -> np.ndarray:
        """Rows to exclude from the shared statistics for one aspect."""
        hashes = {self.snapshot.row_sequence_hash[r] for r in context_rows if r >= 0}
        return np.unique(
            np.concatenate(
                (
                    self.excluded,
                    np.asarray(
                        [r for h in hashes for r in self.snapshot.rows_with_sequence(h)],
                        dtype=np.int64,
                    ),
                    context_rows[context_rows >= 0],
                )
            )
        )

    def term_counts(self, cols: np.ndarray, excluded: np.ndarray | None = None) -> np.ndarray:
        """Positive counts per column with excluded rows removed."""
        base = self.snapshot.term_count[cols]
        rows = self.excluded if excluded is None else excluded
        return base - excluded_counts(self.snapshot.labels.propagated, rows, cols)

    def taxon_decision(self, term: str, taxon: int | None):
        key = (term, taxon)
        if not hasattr(self, "_taxon_cache"):
            self._taxon_cache: dict[tuple, str] = {}
        if key not in self._taxon_cache:
            self._taxon_cache[key] = self.snapshot.taxonomy.decide(
                self.snapshot.ontology, term, taxon
            )
        return self._taxon_cache[key]

    def eligible_positive_counts(self, cols: np.ndarray) -> np.ndarray:
        if not self.snapshot.taxonomy.available:
            return self.term_counts(cols)
        snap = self.snapshot
        counts = snap.compatible_counts[cols].copy()
        if self.excluded.size:
            hits = snap.labels.propagated[self.excluded][:, cols].tocoo()
            for row, j in zip(hits.row, hits.col, strict=True):
                term = str(snap.term_ids[cols[j]])
                if (
                    self.taxon_decision(term, snap.row_taxa[int(self.excluded[row])])
                    != "incompatible"
                ):
                    counts[j] -= 1
        return counts

    def annotated_total(self, aspect: Aspect, excluded: np.ndarray | None = None) -> int:
        """Proteins with any policy positive in ``aspect``, excluded rows removed."""
        annotated = self.snapshot.aspect_annotated[aspect]
        rows = self.excluded if excluded is None else excluded
        return int(annotated.sum() - annotated[rows].sum())

    def prototype_view(
        self, cols: np.ndarray, excluded: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(sums (n, d), support (n,), available (n,))`` for columns, excluded removed.

        ``available`` is False where no prototype exists or leave-out support falls below
        ``min_prototype_support``; such sums are zero.
        """
        snap = self.snapshot
        positions = np.asarray([snap.prototypes.position(c) for c in cols], dtype=object)
        has = np.asarray([p is not None for p in positions], dtype=bool)
        sums = np.zeros((len(cols), snap.vectors.dim), dtype=np.float64)
        support = np.zeros(len(cols), dtype=np.int64)
        if has.any():
            pos = positions[has].astype(np.int64)
            sums[has] = snap.prototypes.sums[pos]
            support[has] = snap.prototypes.support[pos]
            rows = self.excluded if excluded is None else excluded
            if rows.size:
                member = snap.labels.propagated[rows][:, cols[has]]
                used = np.flatnonzero(member.getnnz(axis=1))
                if used.size:
                    sums[has] -= member[used].T @ snap.vectors.vectors(rows[used]).astype(
                        np.float64
                    )
                    support[has] -= np.asarray(member.sum(axis=0)).ravel().astype(np.int64)
        available = has & (support >= self.method.candidates.min_prototype_support)
        sums[~available] = 0.0
        return sums, support, available

    def query_prototype_cosine(self, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sums, support, available = self.prototype_view(cols)
        cos = cosine_to_sums(self.query_vector[None, :], sums)[0]
        cos[~available] = np.nan
        return cos, support

    def direct_terms(self, row: int) -> list[str]:
        direct = self.snapshot.labels.direct
        cols = direct.indices[direct.indptr[row] : direct.indptr[row + 1]]
        return [str(self.snapshot.term_ids[c]) for c in cols]

    def reference_visible(
        self, row: int, target_col: int | None, aspect: Aspect, category: Category
    ) -> VisibleKnowledge:
        """Simulated visible knowledge for reference row ``(row, target)``; the target
        partition is hidden only when the protein actually carries it (otherwise there
        is nothing to hide and the result is the protein's base visible state)."""
        target = None if target_col is None else str(self.snapshot.term_ids[target_col])
        if row not in self._direct_cache:
            self._direct_cache[row] = self.direct_terms(row)
        terms = self._direct_cache[row]
        if target is not None and not any(self.snapshot.ontology.entails(t, target) for t in terms):
            target = None
        key = (row, target, aspect, category)
        if key not in self._visible_cache:
            self._visible_cache[key] = simulated_visible(
                self.snapshot.ontology,
                terms,
                target,
                aspect,
                category,
                seed=self.seed,
                protein_key=int(self.snapshot.vectors.protein_ids[row]),
            )
        return self._visible_cache[key]

    def informative_visible_terms(self, knowledge: VisibleKnowledge, limit: int) -> list[str]:
        """Most specific (highest IC) visible terms that have a label column."""
        snap = self.snapshot
        scored = [
            (snap.term_ic[snap.term_col[t]], t)
            for t in knowledge.terms() - ROOTS
            if t in snap.term_col
        ]
        return [t for _, t in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]]
