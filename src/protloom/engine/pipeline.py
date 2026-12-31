"""Single engine entry point shared by the product and the research runner."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from protloom.config import MethodConfig, SelectionPolicy
from protloom.data.snapshots import Snapshot
from protloom.engine.candidates import Candidate, generate_candidates
from protloom.engine.context import select_context
from protloom.engine.context_pool import build_pools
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
from protloom.engine.predictor import Scorer
from protloom.engine.ranking import rank_predictions
from protloom.engine.request import RequestState
from protloom.mlp import Reranker
from protloom.ontology import Aspect
from protloom.schemas import (
    AspectOutcome,
    AspectPredictions,
    CandidateOrigin,
    ChannelReport,
    ChannelStatus,
    ContextSummary,
    sequence_sha256,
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
        scorer: Scorer | None = None,
        *,
        generative_allowed: bool = False,
        retrospective: bool = False,
        reranker: Reranker | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.method = method
        if reranker is not None and (reranker.snapshot is not snapshot or scorer is not None):
            raise ValueError("Reranker requires its own snapshot and the transfer engine")
        self.reranker = reranker
        self.scorer = scorer
        self.generative_allowed = generative_allowed
        self.retrospective = retrospective and snapshot.manifest.kind == "research"

    def excluded_rows(self, query: EngineQuery) -> np.ndarray:
        """Rows of the query's accession, identical sequences and explicit exclusions."""
        return self._reference_rows(query)[0]

    def _reference_rows(self, query: EngineQuery) -> tuple[np.ndarray, int | None]:
        digest = sequence_sha256(query.sequence)
        matches = self.snapshot.rows_with_sequence(digest)
        rows = set(map(int, query.exclude_rows))
        rows.update(matches)
        query_row = None
        if query.accession:
            record = self.snapshot.store.protein_by_identifier(query.accession)
            if record is not None and record.vector_row is not None:
                rows.add(record.vector_row)
                if record.sequence_sha256 == digest:
                    query_row = record.vector_row
        elif len(matches) == 1:
            query_row = matches[0]
        return np.asarray(sorted(rows), dtype=np.int64), query_row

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
        excluded, query_row = self._reference_rows(query)
        return RequestState(
            snapshot=snap,
            method=self.method,
            query_vector=np.asarray(query.vector, dtype=np.float32),
            query_descriptor=descriptor,
            excluded=excluded,
            knowledge=query_knowledge(snap.ontology, query.known),
            query_not=query.negated,
            taxon_id=query.taxon_id,
            seed=self.method.seed,
            optional=optional,
            query_row=query_row,
        )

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
        if not candidates:
            return AspectPredictions(
                aspect=aspect,
                outcome=AspectOutcome.NO_CANDIDATES,
                message="No supported candidate terms in the reference.",
            )
        category = state.knowledge.category(aspect)
        calibration = snap.manifest.calibration
        knowledge_strength = knowledge_scalar(state.knowledge, aspect, calibration.n_ref[aspect])
        nearest_similarity = float(state.query_neighbors.similarities[0][0])
        similarity_strength = similarity_scalar(
            nearest_similarity, calibration.similarity_low, calibration.similarity_high
        )
        structural_weight = self.structure_weight(state)
        cand_cols = np.asarray([c.col for c in candidates], dtype=np.int64)
        selections = []
        summary = None
        for bag in range(cfg.pu_bags):
            rows = build_pools(state, aspect, candidates, bag)
            selection = select_context(
                state,
                aspect,
                candidates,
                rows,
                policy,
                k=knowledge_strength,
                s=similarity_strength,
                category=category,
                bag=bag,
                structure_weight=structural_weight,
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
                knowledge_scalar=round(knowledge_strength, 4),
                similarity_scalar=round(similarity_strength, 4),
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
            selections.append(selection)
        statistics_excluded = state.statistical_reference(
            np.concatenate([selection.rows for selection in selections])
        )
        query_inputs = compute_pair_inputs(
            state,
            aspect,
            np.full(len(candidates), -1, dtype=np.int64),
            cand_cols,
            [state.knowledge] * len(candidates),
            statistics_excluded=statistics_excluded,
        )
        contexts = []
        for selection in selections:
            visible = [
                state.reference_visible(int(row), int(col), aspect, category)
                for row, col in zip(selection.rows, selection.cols, strict=True)
            ]
            x_context = pair_features(
                compute_pair_inputs(
                    state,
                    aspect,
                    selection.rows,
                    selection.cols,
                    visible,
                    statistics_excluded=statistics_excluded,
                )
            )
            contexts.append((x_context, selection.y))
        assert summary is not None  # pu_bags >= 1
        return AspectInputs(
            candidates, query_inputs, pair_features(query_inputs), contexts, summary
        )

    def _predict_aspect(
        self, state: RequestState, aspect: Aspect, policy: SelectionPolicy, limit: int | None
    ) -> AspectPredictions:
        if self.scorer is None:
            neural = (
                self.reranker.score(aspect, state.query_vector, state.excluded)
                if self.reranker is not None and not state.knowledge.closure[aspect]
                else None
            )
            ranked = rank_predictions(state, aspect, limit, neural=neural)
            return AspectPredictions(
                aspect=aspect,
                mlp_head=neural.key if neural is not None else None,
                outcome=AspectOutcome.PREDICTED if ranked else AspectOutcome.NO_CANDIDATES,
                predictions=ranked,
            )
        prepared = self.prepare_aspect(state, aspect, policy)
        if isinstance(prepared, AspectPredictions):
            return prepared
        raw = np.mean([self.scorer(x, y, prepared.x_query) for x, y in prepared.contexts], axis=0)
        return AspectPredictions(
            aspect=aspect,
            outcome=AspectOutcome.PREDICTED,
            predictions=rank_predictions(
                state, aspect, limit, prepared.candidates, raw, prepared.query_inputs
            ),
            context=prepared.summary,
        )
