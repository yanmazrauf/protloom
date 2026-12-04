"""Product orchestration: resolve → known annotations → (gated) prediction → contracts.

The MCP adapter calls :class:`ProtLoomService`. Identity resolution and annotation
display run on the CPU endpoint; scientific inference runs through a
:data:`PredictionBackend` (in-process locally, the Modal worker in deployment), which
receives a typed :class:`PredictionRequest` pinned to one snapshot.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from protloom.config import Environment, MethodConfig, RuntimeSettings
from protloom.data.snapshots import Snapshot, active_snapshot_id, snapshot_path
from protloom.engine.knowledge import KnownTerm
from protloom.engine.predictor import Scorer
from protloom.ontology import (
    EVIDENCE_RELIABILITY,
    Aspect,
    EvidenceGroup,
    Ontology,
    OntologyError,
    evidence_group,
    is_policy_positive,
)
from protloom.providers.quickgo import QuickGOClient
from protloom.providers.uniprot import ProviderUnavailableError, UniProtClient
from protloom.schemas import (
    AnalysisResult,
    Annotation,
    AnnotationOrigin,
    AspectPredictions,
    CandidateOrigin,
    ChannelReport,
    ChannelStatus,
    ComparisonResult,
    EvidenceStatus,
    ProteinCandidate,
    ProteinQuery,
    ResolutionStatus,
    ResolvedProtein,
    Status,
    TermChange,
    Versions,
    sequence_sha256,
)

log = logging.getLogger(__name__)

MAX_DISPLAYED_ANNOTATIONS = 300


class KnownTermIn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    go_id: str
    reliability: float = Field(ge=0, le=1)


class PredictionRequest(BaseModel):
    """Typed, serializable unit of work for the inference worker."""

    model_config = ConfigDict(extra="forbid")
    request_id: str
    snapshot_id: str
    sequence: str
    accession: str | None = None
    taxon_id: int | None = None
    known: list[KnownTermIn] = Field(default_factory=list)
    negated: list[str] = Field(default_factory=list)
    aspects: list[Aspect]
    limit: int
    generative_enrichment: bool = False  # requested by the user
    generative_allowed: bool = False  # server-side capability decision (never client-set)
    reference_embedding_only: bool = False


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    message: str | None = None
    aspects: list[AspectPredictions] = Field(default_factory=list)
    versions: Versions | None = None
    timing_ms: dict[str, float] = Field(default_factory=dict)
    embedding: str | None = None  # "reused" | "encoded"
    channels: list[ChannelReport] = Field(default_factory=list)
    effective_mode: Literal["standard", "generative_enrichment"] = "standard"


PredictionBackend = Callable[[PredictionRequest], PredictionResponse]


class Encoder(Protocol):
    def encode(self, sequences: list[str], max_length: int) -> np.ndarray: ...


class SnapshotRegistry:
    """Loads snapshots by ID with a small LRU cache; never mixes versions in a request."""

    def __init__(self, root: Path, capacity: int = 2) -> None:
        self.root = root
        self.capacity = capacity
        self._cache: OrderedDict[str, Snapshot] = OrderedDict()
        self._lock = threading.Lock()

    def active_id(self) -> str | None:
        return active_snapshot_id(self.root)

    def get(self, snapshot_id: str) -> Snapshot:
        with self._lock:
            if snapshot_id in self._cache:
                self._cache.move_to_end(snapshot_id)
                return self._cache[snapshot_id]
            snapshot = Snapshot(snapshot_path(self.root, snapshot_id))
            self._cache[snapshot_id] = snapshot
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)  # readers holding it keep their reference
            return snapshot


class PredictionGate:
    """Server-side cost controls checked before any worker invocation.

    The rate limit is process-local: adequate only for the single-container private
    deployment (it resets on restart). It is not a billing cap.
    """

    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self._semaphore = threading.BoundedSemaphore(settings.max_concurrent_predictions)
        self._calls: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> str | None:
        """Return a refusal message, or ``None`` after taking a concurrency slot."""
        if not self.settings.prediction_enabled:
            return "Prediction is disabled on this deployment (cost gate is off)."
        now = time.monotonic()
        with self._lock:
            self._calls = [t for t in self._calls if now - t < 60]
            if len(self._calls) >= self.settings.requests_per_minute:
                return "Prediction rate limit reached; try again in a minute."
            if not self._semaphore.acquire(blocking=False):
                return "The prediction worker is busy; try again shortly."
            self._calls.append(now)
        return None

    def release(self) -> None:
        self._semaphore.release()


def _versions(
    snapshot: Snapshot, method: MethodConfig | None = None, model: str | None = None
) -> Versions:
    m = snapshot.manifest
    return Versions(
        snapshot_id=m.snapshot_id,
        snapshot_cutoff=m.cutoff or m.created_at[:10],
        snapshot_kind=m.kind,
        method_fingerprint=method.fingerprint() if method else None,
        selection_policy=method.context.policy.value if method else None,
        model=model,
        encoder=m.encoder.fingerprint,
    )


class ProtLoomService:
    def __init__(
        self,
        settings: RuntimeSettings,
        method: MethodConfig,
        registry: SnapshotRegistry | None,
        backend: PredictionBackend | None,
        uniprot: UniProtClient | None = None,
        quickgo: QuickGOClient | None = None,
        reserve_prediction: Callable[[], bool] | None = None,
    ) -> None:
        self.settings = settings
        self.method = method
        self.registry = registry
        self.backend = backend
        self.uniprot = uniprot if settings.live_providers else None
        self.quickgo = quickgo if settings.live_providers else None
        self.gate = PredictionGate(settings)
        self.reserve_prediction = reserve_prediction

    # ------------------------------------------------------------------ snapshot

    def _snapshot(self) -> Snapshot | None:
        if self.registry is None:
            return None
        snapshot_id = self.registry.active_id()
        if snapshot_id is None:
            return None
        snapshot = self.registry.get(snapshot_id)
        if (
            self.settings.environment == Environment.PRODUCTION
            and snapshot.manifest.kind == "synthetic_fixture"
        ):
            log.error("synthetic fixture snapshot is active in production; refusing")
            return None
        return snapshot

    def readiness(self) -> dict[str, object]:
        snapshot = self._snapshot()
        return {
            "snapshot_ready": snapshot is not None,
            "snapshot_id": snapshot.id if snapshot else None,
            "snapshot_kind": snapshot.manifest.kind if snapshot else None,
            "prediction_enabled": self.settings.prediction_enabled and self.backend is not None,
            "live_providers": self.settings.live_providers,
        }

    # ------------------------------------------------------------------ search

    def search(
        self, name: str, organism: str | None, limit: int
    ) -> tuple[Status, list[ProteinCandidate], str | None]:
        if self.uniprot is not None:
            try:
                return Status.OK, self.uniprot.search(name, organism, limit), None
            except ProviderUnavailableError:
                log.warning("UniProt search unavailable; falling back to snapshot")
        snapshot = self._snapshot()
        if snapshot is None:
            return (
                Status.PROVIDER_UNAVAILABLE,
                [],
                "UniProt is unavailable and no snapshot is ready.",
            )
        records = snapshot.store.search(name, organism, limit)
        return (
            Status.OK,
            [
                ProteinCandidate(
                    accession=r.accession,
                    entry_name=r.entry_name,
                    protein_name=r.name,
                    gene=r.gene,
                    organism=r.organism_name,
                    taxon_id=r.organism_id,
                    length=r.length,
                    reviewed=True,
                )
                for r in records
            ],
            f"Results from reference snapshot {snapshot.id} (live search unavailable).",
        )

    # ------------------------------------------------------------------ analysis

    def analyze(self, query: ProteinQuery) -> AnalysisResult:
        """Resolve identity and known annotations without prediction."""
        return _trim(self._analyze(query)[0])

    def _analyze(self, query: ProteinQuery) -> tuple[AnalysisResult, str | None]:
        """Resolve identity and known annotations. Returns ``(result, sequence)``."""
        if self.settings.public_serving and query.sequence:
            return AnalysisResult(
                status=Status.UNSUPPORTED_SEQUENCE,
                message="Public access uses reviewed UniProt accessions or protein names.",
            ), None
        snapshot = self._snapshot()
        if snapshot is None:
            return AnalysisResult(
                status=Status.NOT_READY, message="No validated reference snapshot is active."
            ), None
        result = AnalysisResult(
            status=Status.OK,
            versions=_versions(snapshot),
            lookup_time=datetime.now(UTC),
            evidence=EvidenceStatus(generative_capability=self.settings.generative_enrichment),
        )
        sequence: str | None = None
        if query.sequence:
            sequence = query.sequence
            limits = self.method.limits
            if not limits.min_sequence_length <= len(sequence) <= limits.max_sequence_length:
                result.status = Status.UNSUPPORTED_SEQUENCE
                result.message = (
                    f"Sequence length {len(sequence)} is outside the supported range "
                    f"{limits.min_sequence_length}-{limits.max_sequence_length}."
                )
                return result, None
            result.protein = ResolvedProtein(
                status=ResolutionStatus.SEQUENCE_ONLY,
                display_name="User-provided sequence",
                length=len(sequence),
                source="user_sequence",
            )
            result.annotation_source = "none"
            result.warnings.append("User sequences are not sent to external biological providers.")
        else:
            accession = query.accession
            if query.name:
                status, candidates, note = self.search(query.name, query.organism, 10)
                if status != Status.OK:
                    result.status, result.message = status, note
                    return result, None
                if len(candidates) != 1:
                    result.status = Status.AMBIGUOUS_IDENTITY if candidates else Status.NOT_FOUND
                    result.message = (
                        "Several proteins match; choose an accession."
                        if candidates
                        else "No reviewed protein matches that name."
                    )
                    result.protein = ResolvedProtein(
                        status=ResolutionStatus.AMBIGUOUS,
                        display_name=query.name,
                        source="live" if self.uniprot else "snapshot",
                        candidates=candidates,
                    )
                    return result, None
                accession = candidates[0].accession
            assert accession is not None
            if "-" in accession:
                result.status = Status.INVALID_INPUT
                result.message = (
                    "Isoform accessions are not resolved automatically; "
                    "provide the isoform sequence instead."
                )
                return result, None
            sequence = self._resolve_accession(accession, snapshot, result)
            if sequence is None:
                return result, None
            self._attach_annotations(accession, snapshot, result)
        taxon = result.protein.taxon_id if result.protein else None
        if not snapshot.taxonomy.available or taxon not in snapshot.taxonomy.lineages:
            result.warnings.append("Taxonomic compatibility could not be checked for this protein.")
        elif any(
            not a.negated
            and snapshot.taxonomy.decide(snapshot.ontology, a.go_id, taxon) == "incompatible"
            for a in result.known_annotations
        ):
            result.warnings.append(
                "An observed annotation conflicts with the snapshot's taxon constraints."
            )
        self._attach_assumptions(query.assumptions, snapshot, result)
        return result, sequence

    def _resolve_accession(
        self, accession: str, snapshot: Snapshot, result: AnalysisResult
    ) -> str | None:
        if self.uniprot is not None:
            try:
                entry = self.uniprot.entry(accession)
            except ProviderUnavailableError:
                result.warnings.append("UniProt is unavailable; using the reference snapshot.")
            else:
                if entry is None:
                    result.status = Status.NOT_FOUND
                    result.message = f"{accession} is not an active UniProtKB entry."
                    return None
                result.protein = ResolvedProtein(
                    status=ResolutionStatus.RESOLVED,
                    accession=entry.accession,
                    display_name=entry.protein_name or entry.entry_name or entry.accession,
                    organism=entry.organism,
                    taxon_id=entry.taxon_id,
                    length=len(entry.sequence),
                    source="live",
                )
                return entry.sequence
        record = snapshot.store.protein_by_identifier(accession)
        if record is None:
            result.status = (
                Status.PROVIDER_UNAVAILABLE if self.uniprot is not None else Status.NOT_FOUND
            )
            result.message = f"{accession} could not be resolved (not in snapshot {snapshot.id})."
            return None
        result.protein = ResolvedProtein(
            status=ResolutionStatus.RESOLVED,
            accession=record.accession,
            display_name=record.name or record.accession,
            organism=record.organism_name,
            taxon_id=record.organism_id,
            length=record.length,
            source="snapshot",
        )
        return snapshot.store.sequence(record.protein_id)

    def _attach_annotations(
        self, accession: str, snapshot: Snapshot, result: AnalysisResult
    ) -> None:
        ontology = snapshot.ontology
        policy = self.method.evidence.positive_policy
        rows: list[tuple[str, str, str, bool, str | None, str | None, str | None]] = []
        source: Literal["live", "snapshot"] = "snapshot"
        if self.quickgo is not None:
            try:
                live = self.quickgo.annotations(accession)
                rows = [
                    (
                        a.go_id,
                        a.evidence_code,
                        a.relation,
                        a.negated,
                        a.reference,
                        a.assigned_by,
                        a.date,
                    )
                    for a in live
                ]
                source = "live"
            except ProviderUnavailableError as exc:
                result.warnings.append(
                    f"Live annotations unavailable ({type(exc).__name__}); "
                    "showing snapshot annotations, which may be stale."
                )
        if source == "snapshot":
            record = snapshot.store.protein_by_identifier(accession)
            if record is None:
                result.annotation_source = "unavailable"
                result.warnings.append(
                    "No annotation source is available for this protein; "
                    "this does not mean it has no annotations."
                )
                return
            rows = [
                (
                    a.go_id,
                    a.evidence_code,
                    a.relation or "",
                    a.negated,
                    a.reference,
                    a.assigned_by,
                    a.annotation_date,
                )
                for a in snapshot.store.annotations([record.protein_id])
            ]
            result.warnings.append(
                f"Annotations from snapshot {snapshot.id} "
                f"(cutoff {_versions(snapshot).snapshot_cutoff})."
            )
        result.annotation_source = source
        names = snapshot.store.term_names(r[0] for r in rows)
        seen: set[tuple] = set()
        unmapped = 0
        for go_id, code, relation, negated, reference, assigned_by, date in rows:
            try:
                canonical = ontology.canonical(go_id)
            except OntologyError:
                unmapped += 1
                continue
            key = (canonical, code, relation, negated, reference)
            if key in seen:
                continue
            seen.add(key)
            group = evidence_group(code)
            result.known_annotations.append(
                Annotation(
                    go_id=canonical,
                    name=names.get(canonical) or ontology.terms[canonical].name,
                    aspect=ontology.aspect(canonical),
                    origin=AnnotationOrigin.ASSERTED,
                    evidence_code=code or None,
                    evidence_group=group,
                    relation=relation or None,
                    negated=negated,
                    reference=reference,
                    assigned_by=assigned_by,
                    date=date,
                    source=source,
                    used_as_knowledge=is_policy_positive(code, relation, negated, policy),
                )
            )
        if unmapped:
            result.warnings.append(
                f"{unmapped} annotations use GO terms not resolvable in the "
                "snapshot ontology and were not used."
            )
        result.known_annotations.sort(
            key=lambda a: (a.aspect.value, not a.used_as_knowledge, a.go_id)
        )

    def _attach_assumptions(
        self, assumptions: list[str], snapshot: Snapshot, result: AnalysisResult
    ) -> None:
        if len(assumptions) > self.method.limits.max_assumptions:
            result.status = Status.INVALID_INPUT
            result.message = f"At most {self.method.limits.max_assumptions} assumptions."
            return
        ontology: Ontology = snapshot.ontology
        negated = {a.go_id for a in result.known_annotations if a.negated}
        for raw in assumptions:
            try:
                go_id = ontology.canonical(raw)
            except OntologyError as exc:
                result.rejected_assumptions.append(f"{raw}: {exc}")
                continue
            if (
                snapshot.taxonomy.decide(
                    ontology, go_id, result.protein.taxon_id if result.protein else None
                )
                == "incompatible"
            ):
                result.rejected_assumptions.append(
                    f"{raw}: incompatible with the resolved organism"
                )
                continue
            if ontology.is_root(go_id):
                result.rejected_assumptions.append(f"{raw}: root terms carry no information")
                continue
            if negated & (ontology.ancestors(go_id) | {go_id}):
                result.rejected_assumptions.append(f"{raw}: conflicts with a NOT annotation")
                continue
            if go_id != raw:
                result.warnings.append(f"Assumption {raw} was mapped to {go_id}.")
            if any(a.go_id == go_id for a in result.assumptions):
                continue
            result.assumptions.append(
                Annotation(
                    go_id=go_id,
                    name=ontology.terms[go_id].name,
                    aspect=ontology.aspect(go_id),
                    origin=AnnotationOrigin.USER_ASSUMPTION,
                    evidence_group=EvidenceGroup.USER_ASSUMPTION,
                    source="user",
                    used_as_knowledge=True,
                )
            )

    # ------------------------------------------------------------------ prediction

    def _known_terms(self, result: AnalysisResult) -> tuple[list[KnownTermIn], list[str]]:
        known: dict[str, float] = {}
        for ann in [*result.known_annotations, *result.assumptions]:
            if ann.used_as_knowledge and not ann.negated:
                group = ann.evidence_group or EvidenceGroup.NO_DATA
                known[ann.go_id] = max(known.get(ann.go_id, 0.0), EVIDENCE_RELIABILITY[group])
        positives = set(known)
        negated = sorted(
            {a.go_id for a in result.known_annotations if a.negated and a.go_id not in positives}
        )
        return [KnownTermIn(go_id=g, reliability=r) for g, r in sorted(known.items())], negated

    def predict(self, query: ProteinQuery) -> AnalysisResult:
        result, sequence = self._analyze(query)
        if result.status != Status.OK or sequence is None:
            return _trim(result)
        assert result.versions is not None  # set for every OK analysis
        return _trim(self._run(query, result, sequence, result.versions.snapshot_id))

    def _run(
        self, query: ProteinQuery, result: AnalysisResult, sequence: str, snapshot_id: str
    ) -> AnalysisResult:
        result.evidence = EvidenceStatus(
            requested_mode="generative_enrichment" if query.generative_enrichment else "standard",
            generative_capability=self.settings.generative_enrichment,
        )
        if self.backend is None:
            result.status = Status.MODEL_UNAVAILABLE
            result.message = "No prediction backend is configured."
            return result
        refusal = self.gate.acquire()
        if refusal:
            result.status, result.message = Status.CAPACITY_EXHAUSTED, refusal
            if query.generative_enrichment:
                result.evidence.channels = [
                    ChannelReport(
                        source=CandidateOrigin.GENERATIVE,
                        status=ChannelStatus.BUDGET_BLOCKED,
                        reason=refusal,
                    )
                ]
            return result
        known, negated = self._known_terms(result)
        request = PredictionRequest(
            request_id=uuid.uuid4().hex,
            snapshot_id=snapshot_id,
            sequence=sequence,
            accession=result.protein.accession if result.protein else None,
            known=known,
            taxon_id=result.protein.taxon_id if result.protein else None,
            negated=negated,
            aspects=query.aspects,
            limit=min(query.limit, self.method.limits.max_results),
            generative_enrichment=query.generative_enrichment,
            generative_allowed=self.settings.generative_enrichment,
            reference_embedding_only=self.settings.public_serving,
        )
        start = time.perf_counter()
        try:
            if self.settings.public_serving:
                try:
                    reserved = self.reserve_prediction is not None and self.reserve_prediction()
                except Exception as exc:
                    log.warning("Public prediction quota unavailable: %s", type(exc).__name__)
                    result.message = "Public prediction quota could not be checked."
                    result.status = Status.CAPACITY_EXHAUSTED
                    return result
                if not reserved:
                    result.status = Status.CAPACITY_EXHAUSTED
                    result.message = "The shared public prediction quota has been reached."
                    return result
            response = self.backend(request)
        finally:
            self.gate.release()
        log.info(
            "prediction request=%s snapshot=%s status=%s ms=%.0f",
            request.request_id,
            snapshot_id,
            response.status.value,
            (time.perf_counter() - start) * 1000,
        )
        result.status = response.status
        result.message = response.message
        result.predictions = response.aspects
        if response.versions:
            result.versions = response.versions
        result.timing_ms = response.timing_ms
        result.evidence.channels = response.channels
        result.evidence.effective_mode = response.effective_mode
        if query.generative_enrichment and response.effective_mode != "generative_enrichment":
            reason = next(
                (
                    c.reason
                    for c in response.channels
                    if c.source == CandidateOrigin.GENERATIVE and c.reason
                ),
                None,
            )
            result.warnings.append(
                "Generative enrichment was requested but not applied; "
                f"standard analysis shown ({reason or 'unavailable'})."
            )
        return result

    def compare(self, query: ProteinQuery, additional: list[str]) -> ComparisonResult:
        """Before/after predictions with the same protein, snapshot and settings."""
        base, sequence = self._analyze(query)
        if base.status != Status.OK or base.versions is None or sequence is None:
            return ComparisonResult(status=base.status, message=base.message, before=_trim(base))
        assert self.registry is not None
        snapshot_id = base.versions.snapshot_id
        snapshot = self.registry.get(snapshot_id)
        before = _trim(self._run(query, base.model_copy(deep=True), sequence, snapshot_id))
        if before.status != Status.OK or before.versions is None:
            return ComparisonResult(status=before.status, message=before.message, before=before)
        after_query = query.model_copy(
            update={"assumptions": list(dict.fromkeys([*query.assumptions, *additional]))}
        )
        after = base
        after.assumptions = []
        after.rejected_assumptions = []
        self._attach_assumptions(after_query.assumptions, snapshot, after)
        if after.status != Status.OK:
            return ComparisonResult(status=after.status, message=after.message, before=before)
        after = _trim(self._run(after_query, after, sequence, snapshot_id))
        if after.status != Status.OK or after.versions is None:
            return ComparisonResult(
                status=after.status, message=after.message, before=before, after=after
            )
        comparable = (
            before.versions.snapshot_id == after.versions.snapshot_id
            and before.versions.method_fingerprint == after.versions.method_fingerprint
            and before.evidence.effective_mode == after.evidence.effective_mode
        )
        return ComparisonResult(
            status=Status.OK,
            before=before,
            after=after,
            added_assumptions=[
                a.go_id
                for a in after.assumptions
                if a.go_id not in {b.go_id for b in before.assumptions}
            ],
            changes=align_changes(before, after),
            comparable=comparable,
            message=None
            if comparable
            else "Snapshots, methods or evidence modes differ; scores not comparable.",
        )


def _trim(result: AnalysisResult) -> AnalysisResult:
    """Bound the payload: annotation lists beyond the display cap are summarized."""
    total = len(result.known_annotations)
    if total > MAX_DISPLAYED_ANNOTATIONS:
        result.known_annotations = result.known_annotations[:MAX_DISPLAYED_ANNOTATIONS]
        result.warnings.append(f"Showing {MAX_DISPLAYED_ANNOTATIONS} of {total} annotations.")
    return result


def align_changes(before: AnalysisResult, after: AnalysisResult) -> list[TermChange]:
    def index(result: AnalysisResult) -> dict[str, tuple]:
        return {p.go_id: (p, a.aspect) for a in result.predictions for p in a.predictions}

    b, a = index(before), index(after)
    now_known = {x.go_id for x in after.assumptions}
    changes = []
    for go_id in sorted(set(b) | set(a)):
        pb = b.get(go_id, (None, None))[0]
        pa = a.get(go_id, (None, None))[0]
        ref = pa or pb
        if pb and not pa:
            kind = "now_known" if go_id in now_known else "removed"
        elif pa and not pb:
            kind = "new"
        elif abs(pa.score - pb.score) > 1e-6 or pa.rank != pb.rank:
            kind = "changed"
        else:
            kind = "unchanged"
        changes.append(
            TermChange(
                go_id=go_id,
                name=ref.name,
                aspect=ref.aspect,
                change=kind,
                before_score=pb.score if pb else None,
                after_score=pa.score if pa else None,
                before_rank=pb.rank if pb else None,
                after_rank=pa.rank if pa else None,
            )
        )
    order = {"new": 0, "now_known": 1, "removed": 2, "changed": 3, "unchanged": 4}
    return sorted(changes, key=lambda c: (order[c.change], c.aspect.value, c.go_id))


# ---------------------------------------------------------------------- worker side


def run_prediction(
    request: PredictionRequest,
    registry: SnapshotRegistry,
    method: MethodConfig,
    scorer_factory: Callable[[], Scorer],
    encoder_factory: Callable[[], Encoder] | None = None,
) -> PredictionResponse:
    """Execute a prediction on the worker (or in-process locally)."""
    from protloom.engine.pipeline import Engine, EngineQuery
    from protloom.engine.predictor import ModelUnavailableError
    from protloom.providers.prott5 import FINGERPRINT, UnsupportedSequenceError

    try:
        snapshot = registry.get(request.snapshot_id)
    except (OSError, ValueError) as exc:
        log.error("snapshot %s unavailable: %s", request.snapshot_id, type(exc).__name__)
        return PredictionResponse(
            status=Status.NOT_READY, message="Reference snapshot unavailable."
        )
    start = time.perf_counter()
    rows = snapshot.rows_with_sequence(sequence_sha256(request.sequence))
    if rows:
        vector = snapshot.vectors.vectors(np.asarray(rows[:1]))[0]
        embedding = "reused"
    else:
        if request.reference_embedding_only:
            return PredictionResponse(
                status=Status.UNSUPPORTED_SEQUENCE,
                message="A stored embedding is required for public predictions.",
            )
        compat = snapshot.manifest.encoder.compatibility or ""
        if encoder_factory is None or not (compat.startswith("verified") and FINGERPRINT in compat):
            return PredictionResponse(
                status=Status.UNSUPPORTED_SEQUENCE,
                message="This sequence is not in the reference snapshot and runtime encoding "
                "has not been validated against the snapshot's embedding space.",
            )
        try:
            vector = encoder_factory().encode(
                [request.sequence], method.limits.max_sequence_length
            )[0]
        except UnsupportedSequenceError as exc:
            return PredictionResponse(status=Status.UNSUPPORTED_SEQUENCE, message=str(exc))
        embedding = "encoded"
    embed_ms = (time.perf_counter() - start) * 1000
    try:
        scorer = scorer_factory()
        engine = Engine(snapshot, method, scorer, generative_allowed=request.generative_allowed)
        result = engine.predict(
            EngineQuery(
                vector=vector,
                sequence=request.sequence,
                aspects=request.aspects,
                known=[KnownTerm(k.go_id, k.reliability) for k in request.known],
                negated=frozenset(request.negated),
                accession=request.accession,
                taxon_id=request.taxon_id,
                limit=request.limit,
                generative_enrichment=request.generative_enrichment,
            )
        )
    except ModelUnavailableError as exc:
        return PredictionResponse(status=Status.MODEL_UNAVAILABLE, message=str(exc))
    model = getattr(scorer, "identity", type(scorer).__name__)
    return PredictionResponse(
        status=Status.OK,
        aspects=result.aspects,
        versions=_versions(snapshot, method, model),
        timing_ms={"embedding": embed_ms, **result.timing_ms},
        embedding=embedding,
        channels=result.channels,
        effective_mode=result.effective_mode,
    )
