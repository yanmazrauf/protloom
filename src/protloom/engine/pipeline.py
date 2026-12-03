"""Single engine entry point shared by the product and the research runner."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from protloom.config import MethodConfig, SelectionPolicy
from protloom.data.snapshots import Snapshot
from protloom.engine.candidates import Candidate, generate_candidates
from protloom.engine.context import build_pools, select_context, visible_for
from protloom.engine.evidence import resolve_optional_evidence, structure_quality
from protloom.engine.features import (
    PairInputs,
    compute_pair_inputs,
    pair_features,
    protein_descriptors,
)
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
    OPTIONAL_SOURCES,
    AspectOutcome,
    AspectPredictions,
    CandidateOrigin,
    ChannelReport,
    ChannelStatus,
    ContextSummary,
    EvidenceSummary,
    Prediction,
    PredictionEvidence,
    SupportingNeighbor,
    sequence_sha256,
)

log = logging.getLogger(__name__)

OPTIONAL_LIMITATIONS = {
    CandidateOrigin.STRUCTURE: "Structural resemblance to annotated proteins (predicted "
    "AlphaFold DB models); similar structure does not establish equivalent function.",
    CandidateOrigin.GENERATIVE: "Experimental evidence from vetted generative research "
    "artifacts; a hypothesis source, not an experimental annotation.",
}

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
    taxon_id: int | None = None
    limit: int | None = 20
    generative_enrichment: bool = False  # request for the optional vetted channel


@dataclass
class AspectInputs:
    candidates: list[Candidate]
    query_inputs: PairInputs
    x_query: np.ndarray
    contexts: list[tuple[np.ndarray, np.ndarray]]  # (X_context, y_context) per PU bag
    summary: ContextSummary


@dataclass
class EngineResult:
    aspects: list[AspectPredictions]
    timing_ms: dict[str, float] = field(default_factory=dict)
    channels: list[ChannelReport] = field(default_factory=list)
    candidate_origins: dict[str, list[str]] = field(default_factory=dict)

    @property
    def effective_mode(self) -> Literal["standard", "generative_enrichment"]:
        generative = next(
            (c for c in self.channels if c.source == CandidateOrigin.GENERATIVE), None
        )
        contributed = generative is not None and generative.status == ChannelStatus.AVAILABLE
        return "generative_enrichment" if contributed else "standard"


class Engine:
    def __init__(
        self,
        snapshot: Snapshot,
        method: MethodConfig,
        scorer: Scorer,
        *,
        generative_allowed: bool = False,
        retrospective: bool = False,
    ) -> None:
        self.snapshot = snapshot
        self.method = method
        self.scorer = scorer
        self.generative_allowed = generative_allowed
        self.retrospective = retrospective and snapshot.manifest.kind == "research"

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

    def request_state(self, query: EngineQuery) -> RequestState:
        snap = self.snapshot
        descriptor = protein_descriptors(
            [query.sequence], query.vector[None, :], snap.pca_mean, snap.pca_components
        )[0]
        optional = resolve_optional_evidence(
            snap,
            self.method,
            generative_requested=query.generative_enrichment,
            retrospective=self.retrospective,
            generative_allowed=self.generative_allowed,
        )
        return RequestState(
            snapshot=snap,
            method=self.method,
            query_vector=np.asarray(query.vector, dtype=np.float32),
            query_descriptor=descriptor,
            excluded=self.excluded_rows(query),
            knowledge=query_knowledge(snap.ontology, query.known),
            query_not=query.negated,
            taxon_id=query.taxon_id,
            seed=self.method.seed,
            optional=optional,
            query_row=self._query_row(query),
        )

    def _query_row(self, query: EngineQuery) -> int | None:
        """The query's own reference row, only if its sequence is identical (structures
        are tied to an exact sequence)."""
        if not query.accession:
            matches = self.snapshot.rows_with_sequence(sequence_sha256(query.sequence))
            return matches[0] if len(matches) == 1 else None
        record = self.snapshot.store.protein_by_identifier(query.accession)
        if record is None or record.vector_row is None:
            return None
        if record.sequence_sha256 != sequence_sha256(query.sequence):
            return None
        return record.vector_row

    def structure_weight(self, state: RequestState) -> float:
        """λ for the relevance blend: fixed weight, or weight × query structural quality."""
        cfg = self.method.structure
        _, scores = state.structure_neighbors()
        if not scores.size or cfg.weight == 0:
            return 0.0
        return cfg.weight * (structure_quality(scores) if cfg.integration == "adaptive" else 1.0)

    def predict(self, query: EngineQuery, policy: SelectionPolicy | None = None) -> EngineResult:
        timing: dict[str, float] = {}
        start = time.perf_counter()
        policy = policy or self.method.context.policy
        state = self.request_state(query)
        timing["retrieval"] = (time.perf_counter() - start) * 1000
        results = []
        contributions: dict[CandidateOrigin, int] = {}
        for aspect in query.aspects:
            t0 = time.perf_counter()
            results.append(self._predict_aspect(state, aspect, policy, query.limit))
            for origin, n in (
                results[-1].context.candidate_sources.items() if results[-1].context else []
            ):
                contributions[CandidateOrigin(origin)] = (
                    contributions.get(CandidateOrigin(origin), 0) + n
                )
            timing[f"aspect_{aspect.value}"] = (time.perf_counter() - t0) * 1000
        timing["total"] = (time.perf_counter() - start) * 1000
        return EngineResult(
            aspects=results,
            timing_ms=timing,
            channels=self._channel_reports(state, contributions),
            candidate_origins=state.candidate_origins,
        )

    def _channel_reports(
        self, state: RequestState, contributions: dict[CandidateOrigin, int]
    ) -> list[ChannelReport]:
        """Per-request optional channel status, refined by actual applicability."""
        reports = []
        for origin in (CandidateOrigin.STRUCTURE, CandidateOrigin.GENERATIVE):
            report = state.optional.reports[origin].model_copy()
            if report.status == ChannelStatus.AVAILABLE:
                report.candidates = contributions.get(origin, 0)
                if origin == CandidateOrigin.STRUCTURE and not state.structure_neighbors()[0].size:
                    report.status = ChannelStatus.UNAVAILABLE
                    report.reason = "No validated structure or structural neighbors for this query"
                elif report.candidates == 0:
                    report.status = ChannelStatus.INELIGIBLE
                    report.reason = "No eligible evidence for this protein's candidate functions"
            reports.append(report)
        return reports

    def prepare_aspect(
        self, state: RequestState, aspect: Aspect, policy: SelectionPolicy
    ) -> AspectInputs | AspectPredictions:
        """Candidates, query features and per-bag contexts; or an abstention."""
        snap = self.snapshot
        cfg = self.method.context
        pool = generate_candidates(state, aspect)
        candidates = pool.candidates
        state.candidate_origins.update(
            {c.go_id: sorted(o.value for o in c.origins) for c in candidates}
        )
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
        query_inputs = compute_pair_inputs(
            state,
            aspect,
            np.full(len(candidates), -1, dtype=np.int64),
            cand_cols,
            [state.knowledge] * len(candidates),
        )
        contexts = []
        summary = None
        for bag in range(cfg.pu_bags):
            rows = build_pools(state, aspect, candidates, bag)
            selection = select_context(
                state,
                aspect,
                candidates,
                rows,
                policy,
                k,
                s,
                category,
                bag,
                structure_weight=self.structure_weight(state),
            )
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
                selector=selection.diagnostics,
                candidate_sources={o.value: n for o, n in pool.contributions.items()},
            )
            if min(n_pos, n_neg) < cfg.min_rows_per_class:
                return AspectPredictions(
                    aspect=aspect,
                    outcome=AspectOutcome.INSUFFICIENT_CONTEXT,
                    context=summary,
                    message=f"Context has {n_pos} positive and {n_neg} provisional negative "
                    f"rows; at least {cfg.min_rows_per_class} of each are required.",
                )
            visible = visible_for(
                state, selection.rows, selection.cols, selection.y.astype(bool), aspect, category
            )
            x_context = pair_features(
                compute_pair_inputs(state, aspect, selection.rows, selection.cols, visible)
            )
            contexts.append((x_context, selection.y))
        assert summary is not None  # pu_bags >= 1
        return AspectInputs(
            candidates, query_inputs, pair_features(query_inputs), contexts, summary
        )

    def _predict_aspect(
        self, state: RequestState, aspect: Aspect, policy: SelectionPolicy, limit: int | None
    ) -> AspectPredictions:
        prepared = self.prepare_aspect(state, aspect, policy)
        if isinstance(prepared, AspectPredictions):
            return prepared
        raw = np.mean([self.scorer(x, y, prepared.x_query) for x, y in prepared.contexts], axis=0)
        return AspectPredictions(
            aspect=aspect,
            outcome=AspectOutcome.PREDICTED,
            predictions=self._rank(state, prepared.candidates, raw, prepared.query_inputs, limit),
            context=prepared.summary,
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
        if snap.taxonomy.available and state.taxon_id is not None:
            raw_by_go = {
                go: value
                for go, value in raw_by_go.items()
                if state.taxon_decision(go, state.taxon_id) != "incompatible"
            }
        final = propagate_scores(snap.ontology, raw_by_go)
        order = sorted(
            (i for i, candidate in enumerate(candidates) if candidate.go_id in final),
            key=lambda i: (-final[candidates[i].go_id][0], candidates[i].go_id),
        )
        order = order[:limit] if limit else order
        names = snap.store.term_names(candidates[i].go_id for i in order)
        support_rows = self._supporting_neighbors(state, [candidates[i] for i in order])
        eligible_counts = state.eligible_positive_counts(np.array([c.col for c in candidates]))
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
                        eligible_positives=int(eligible_counts[i]),
                        taxon_decision=state.taxon_decision(cand.go_id, state.taxon_id),
                        neighbors=support_rows.get(cand.col, []),
                        prototype_support=int(inputs.proto_support[i])
                        if np.isfinite(proto)
                        else None,
                        prototype_similarity=round(float(proto), 4) if np.isfinite(proto) else None,
                        related_known_term=cand.related_term,
                        additional=[
                            EvidenceSummary(
                                source=record.source,
                                score=round(record.score, 4),
                                score_kind=record.score_kind,
                                version=record.source_version,
                                support=list(record.support),
                                experimental=record.experimental,
                                limitations=[OPTIONAL_LIMITATIONS[record.source]],
                            )
                            for origin, record in sorted(cand.evidence.items())
                            if origin in OPTIONAL_SOURCES
                        ],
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
