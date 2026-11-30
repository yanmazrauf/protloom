"""Single engine entry point shared by the product and the research runner."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from protloom.config import MethodConfig, SelectionPolicy
from protloom.data.snapshots import Snapshot
from protloom.engine.candidates import Candidate, generate_candidates
from protloom.engine.context import build_pools, select_context, visible_for
from protloom.engine.features import compute_pair_inputs, pair_features, protein_descriptors
from protloom.engine.knowledge import (
    KnownTerm,
    knowledge_scalar,
    query_knowledge,
    similarity_scalar,
)
from protloom.engine.predictor import Scorer, propagate_scores
from protloom.engine.request import RequestState
from protloom.ontology import Aspect
from protloom.schemas import (
    AspectOutcome,
    AspectPredictions,
    ContextSummary,
    Prediction,
    PredictionEvidence,
    SupportingNeighbor,
    sequence_sha256,
)

log = logging.getLogger(__name__)

LIMITATIONS = (
    "Model score from a frozen tabular foundation model conditioned on reference examples; "
    "not a calibrated probability or experimental evidence."
)


@dataclass(frozen=True)
class EngineQuery:
    """A validated query. ``known`` must already be canonical GO IDs from the snapshot
    ontology and restricted to positives eligible for the knowledge state."""

    vector: np.ndarray
    sequence: str
    aspects: Sequence[Aspect] = tuple(Aspect)
    known: Sequence[KnownTerm] = ()
    negated: frozenset[str] = frozenset()
    accession: str | None = None
    exclude_rows: Sequence[int] = ()
    limit: int | None = 20


@dataclass
class EngineResult:
    aspects: list[AspectPredictions]
    timing_ms: dict[str, float] = field(default_factory=dict)


class Engine:
    def __init__(self, snapshot: Snapshot, method: MethodConfig, scorer: Scorer) -> None:
        self.snapshot = snapshot
        self.method = method
        self.scorer = scorer

    def excluded_rows(self, query: EngineQuery) -> np.ndarray:
        """Rows of the query's accession, identical sequences and explicit exclusions."""
        snap = self.snapshot
        rows = set(map(int, query.exclude_rows))
        rows |= set(snap.rows_with_sequence(sequence_sha256(query.sequence)))
        if query.accession:
            record = snap.store.protein_by_identifier(query.accession)
            if record is not None and record.vector_row is not None:
                rows.add(record.vector_row)
        return np.asarray(sorted(rows), dtype=np.int64)

    def predict(self, query: EngineQuery, policy: SelectionPolicy | None = None) -> EngineResult:
        timing: dict[str, float] = {}
        start = time.perf_counter()
        snap = self.snapshot
        policy = policy or self.method.context.policy
        descriptor = protein_descriptors(
            [query.sequence], query.vector[None, :], snap.pca_mean, snap.pca_components
        )[0]
        state = RequestState(
            snapshot=snap,
            method=self.method,
            query_vector=np.asarray(query.vector, dtype=np.float32),
            query_descriptor=descriptor,
            excluded=self.excluded_rows(query),
            knowledge=query_knowledge(snap.ontology, query.known),
            query_not=query.negated,
            seed=self.method.seed,
        )
        timing["retrieval"] = (time.perf_counter() - start) * 1000
        results = []
        for aspect in query.aspects:
            t0 = time.perf_counter()
            results.append(self._predict_aspect(state, aspect, policy, query.limit))
            timing[f"aspect_{aspect.value}"] = (time.perf_counter() - t0) * 1000
        timing["total"] = (time.perf_counter() - start) * 1000
        return EngineResult(aspects=results, timing_ms=timing)

    def _predict_aspect(
        self, state: RequestState, aspect: Aspect, policy: SelectionPolicy, limit: int | None
    ) -> AspectPredictions:
        snap = self.snapshot
        cfg = self.method.context
        pool = generate_candidates(state, aspect)
        candidates = pool.candidates
        category = state.knowledge.category(aspect)
        cal = snap.manifest.calibration
        k = knowledge_scalar(state.knowledge, aspect, cal.n_ref[aspect])
        top = state.query_neighbors.similarities[0][0]
        s = similarity_scalar(float(top), cal.similarity_low, cal.similarity_high)
        if not candidates:
            return AspectPredictions(
                aspect=aspect,
                outcome=AspectOutcome.NO_CANDIDATES,
                message="No supported candidate terms in the reference.",
            )

        cand_cols = np.asarray([c.col for c in candidates], dtype=np.int64)
        query_rows = np.full(len(candidates), -1, dtype=np.int64)
        query_inputs = compute_pair_inputs(
            state, aspect, query_rows, cand_cols, [state.knowledge] * len(candidates)
        )
        x_query = pair_features(query_inputs)

        bag_scores, summary = [], None
        for bag in range(cfg.pu_bags):
            rows = build_pools(state, aspect, candidates, bag)
            selection = select_context(state, aspect, candidates, rows, policy, k, s, category, bag)
            n_pos = int(selection.y.sum())
            n_neg = int(len(selection.y) - n_pos)
            summary = ContextSummary(
                policy=policy.value,
                budget=cfg.budget,
                rows=len(selection.y),
                positives=n_pos,
                negatives=n_neg,
                pool_rows=selection.pool_rows,
                knowledge_scalar=round(k, 4),
                similarity_scalar=round(s, 4),
                knowledge_category=category.value,
                candidates=len(candidates),
                unsupported_candidates=0,
                shortages=selection.shortages,
            )
            if min(n_pos, n_neg) < cfg.min_rows_per_class:
                return AspectPredictions(
                    aspect=aspect,
                    outcome=AspectOutcome.INSUFFICIENT_CONTEXT,
                    context=summary,
                    message=f"Context has {n_pos} positive and {n_neg} provisional negative rows; "
                    f"at least {cfg.min_rows_per_class} of each are required.",
                )
            visible = visible_for(
                state, selection.rows, selection.cols, selection.y.astype(bool), aspect, category
            )
            x_context = pair_features(
                compute_pair_inputs(state, aspect, selection.rows, selection.cols, visible)
            )
            bag_scores.append(self.scorer(x_context, selection.y, x_query))
        raw = np.mean(bag_scores, axis=0)
        return AspectPredictions(
            aspect=aspect,
            outcome=AspectOutcome.PREDICTED,
            predictions=self._rank(state, candidates, raw, query_inputs, limit),
            context=summary,
        )

    def _rank(
        self,
        state: RequestState,
        candidates: list[Candidate],
        raw: np.ndarray,
        inputs,
        limit: int | None,
    ) -> list[Prediction]:
        snap = self.snapshot
        raw_by_go = {c.go_id: float(r) for c, r in zip(candidates, raw, strict=True)}
        final = propagate_scores(snap.ontology, raw_by_go)
        order = sorted(
            range(len(candidates)),
            key=lambda i: (-final[candidates[i].go_id][0], candidates[i].go_id),
        )
        order = order[:limit] if limit else order
        names = snap.store.term_names(candidates[i].go_id for i in order)
        support_rows = self._supporting_neighbors(state, [candidates[i] for i in order])
        predictions = []
        for rank, i in enumerate(order, start=1):
            cand = candidates[i]
            score, propagated = final[cand.go_id]
            proto = inputs.proto_cos[i]
            predictions.append(
                Prediction(
                    go_id=cand.go_id,
                    name=names.get(cand.go_id, cand.go_id),
                    aspect=snap.term_aspect[cand.col],
                    score=round(score, 6),
                    raw_score=round(raw_by_go[cand.go_id], 6),
                    propagated=propagated,
                    rank=rank,
                    evidence=PredictionEvidence(
                        origins=dict(cand.origins),
                        neighbors=support_rows.get(cand.col, []),
                        prototype_support=int(inputs.proto_support[i])
                        if np.isfinite(proto)
                        else None,
                        prototype_similarity=round(float(proto), 4) if np.isfinite(proto) else None,
                        related_known_term=cand.related_term,
                    ),
                    limitations=[LIMITATIONS],
                )
            )
        return predictions

    def _supporting_neighbors(
        self, state: RequestState, candidates: list[Candidate], per_term: int = 3
    ) -> dict[int, list[SupportingNeighbor]]:
        """Nearest eligible reference proteins positive for each term, with the evidence
        codes of their annotations that entail it. Observed support, not verification."""
        snap = self.snapshot
        rows = state.query_neighbors.rows[0]
        sims = state.query_neighbors.similarities[0]
        valid = rows >= 0
        rows, sims = rows[valid], sims[valid]
        if not rows.size or not candidates:
            return {}
        cols = np.asarray([c.col for c in candidates])
        labels = snap.labels.propagated[rows][:, cols].toarray()
        chosen: dict[int, list[tuple[int, float]]] = {}
        for j, cand in enumerate(candidates):
            hits = np.flatnonzero(labels[:, j])[:per_term]
            chosen[cand.col] = [(int(rows[h]), float(sims[h])) for h in hits]
        needed = sorted({r for v in chosen.values() for r, _ in v})
        records = snap.store.proteins_by_rows(needed)
        annotations = snap.store.annotations(r.protein_id for r in records.values())
        by_protein: dict[int, list] = {}
        for ann in annotations:
            if ann.policy_positive:
                by_protein.setdefault(ann.protein_id, []).append(ann)
        out: dict[int, list[SupportingNeighbor]] = {}
        for cand in candidates:
            items = []
            for row, sim in chosen[cand.col]:
                record = records[row]
                codes = sorted(
                    {
                        a.evidence_code
                        for a in by_protein.get(record.protein_id, [])
                        if snap.ontology.entails(a.go_id, cand.go_id)
                    }
                )
                items.append(
                    SupportingNeighbor(
                        accession=record.accession, similarity=round(sim, 4), evidence_codes=codes
                    )
                )
            out[cand.col] = items
        return out
