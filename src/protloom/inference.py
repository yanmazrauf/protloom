"""Resolve the pinned snapshot and embedding, then invoke the shared inference engine."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, SnapshotError, SnapshotRegistry
from protloom.engine.knowledge import KnownTerm
from protloom.mlp import MODEL_NAME, ModelError, Reranker
from protloom.ontology import Aspect
from protloom.schemas import AspectPredictions, ChannelReport, Status, Versions, sequence_sha256

log = logging.getLogger(__name__)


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
    timeout_s: float | None = Field(default=None, gt=0)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    message: str | None = None
    aspects: list[AspectPredictions] = Field(default_factory=list)
    versions: Versions | None = None
    timing_ms: dict[str, float] = Field(default_factory=dict)
    embedding: Literal["reused", "encoded"] | None = None
    channels: list[ChannelReport] = Field(default_factory=list)
    effective_mode: Literal["standard", "generative_enrichment"] = "standard"


PredictionBackend = Callable[[PredictionRequest], PredictionResponse]


class Encoder(Protocol):
    def encode(self, sequences: list[str], max_length: int) -> np.ndarray: ...


def snapshot_versions(
    snapshot: Snapshot, method: MethodConfig | None = None, reranker: Reranker | None = None
) -> Versions:
    m = snapshot.manifest
    fingerprint = method.transfer_fingerprint() if method else None
    return Versions(
        snapshot_id=m.snapshot_id,
        snapshot_cutoff=m.cutoff,
        snapshot_created_at=m.created_at,
        uniprot_release=m.build_parameters.get("uniprot_release"),
        snapshot_kind=m.kind,
        method_fingerprint=reranker.fingerprint(fingerprint)
        if reranker and fingerprint
        else fingerprint,
        model_bundle=reranker.digest if reranker else None,
        selection_policy="aspect_aware_reranking"
        if reranker
        else ("label_transfer" if method else None),
        model=MODEL_NAME if reranker else ("ProtLoom:label-transfer" if method else None),
        encoder=m.encoder.fingerprint,
    )


def model_backend(
    registry: SnapshotRegistry, method: MethodConfig, model_dir: Path | None
) -> PredictionBackend:
    """Reuse the snapshot-specific classifiers. Load ProtT5 only for novel sequences."""
    from protloom.providers.prott5 import ProtT5Encoder

    model_lock = Lock()
    encoder: ProtT5Encoder | None = None

    def get_encoder() -> ProtT5Encoder:
        nonlocal encoder
        assert model_dir is not None
        with model_lock:
            if encoder is None:
                encoder = ProtT5Encoder(model_dir / "prott5")
            return encoder

    def predict(request: PredictionRequest) -> PredictionResponse:
        return run_prediction(
            request,
            registry,
            method,
            get_encoder if model_dir is not None else None,
            model_dir=model_dir,
        )

    return predict


def _query_embedding(
    snapshot: Snapshot,
    request: PredictionRequest,
    method: MethodConfig,
    encoder_factory: Callable[[], Encoder] | None,
) -> tuple[np.ndarray, Literal["reused", "encoded"]]:
    from protloom.providers.prott5 import FINGERPRINT, UnsupportedSequenceError

    rows = snapshot.rows_with_sequence(sequence_sha256(request.sequence))
    if rows:
        return snapshot.vectors.vectors(np.asarray(rows[:1]))[0], "reused"
    if request.reference_embedding_only:
        raise UnsupportedSequenceError("A stored embedding is required for public predictions.")
    compatibility = snapshot.manifest.encoder.compatibility or ""
    if encoder_factory is None or not (
        compatibility.startswith("verified") and FINGERPRINT in compatibility
    ):
        raise UnsupportedSequenceError(
            "This sequence is not in the reference snapshot and runtime encoding "
            "has not been validated against the snapshot's embedding space."
        )
    vector = encoder_factory().encode([request.sequence], method.limits.max_sequence_length)[0]
    return vector, "encoded"


def run_prediction(
    request: PredictionRequest,
    registry: SnapshotRegistry,
    method: MethodConfig,
    encoder_factory: Callable[[], Encoder] | None = None,
    *,
    model_dir: Path | None = None,
) -> PredictionResponse:
    """Execute a prediction on the worker (or in-process locally)."""
    from protloom.engine.pipeline import Engine, EngineQuery
    from protloom.providers.prott5 import UnsupportedSequenceError

    try:
        snapshot = registry.get(request.snapshot_id)
    except (OSError, ValueError, SnapshotError) as exc:
        log.error("snapshot %s unavailable: %s", request.snapshot_id, type(exc).__name__)
        return PredictionResponse(
            status=Status.NOT_READY, message="Reference snapshot unavailable."
        )
    start = time.perf_counter()
    try:
        vector, embedding = _query_embedding(snapshot, request, method, encoder_factory)
    except UnsupportedSequenceError as exc:
        return PredictionResponse(status=Status.UNSUPPORTED_SEQUENCE, message=str(exc))
    embed_ms = (time.perf_counter() - start) * 1000
    try:
        reranker = None
        if snapshot.manifest.kind != "synthetic_fixture" or model_dir is not None:
            if model_dir is None:
                raise ModelError("Missing model directory")
            key = ("mlp", model_dir)
            cached = snapshot.artifact_cache.get(key)
            if not isinstance(cached, Reranker):
                cached = Reranker(snapshot, model_dir)
                snapshot.artifact_cache[key] = cached
            reranker = cached
        engine = Engine(
            snapshot, method, reranker=reranker, generative_allowed=request.generative_allowed
        )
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
    except (OSError, ModelError, KeyError, ValueError) as exc:
        log.error("Prediction unavailable for %s: %s", snapshot.id, type(exc).__name__)
        return PredictionResponse(status=Status.NOT_READY, message="Prediction model unavailable.")
    return PredictionResponse(
        status=Status.OK,
        aspects=result.aspects,
        versions=snapshot_versions(snapshot, method, reranker),
        timing_ms={"embedding": embed_ms, **result.timing_ms},
        embedding=embedding,
        channels=result.channels,
        effective_mode=result.effective_mode,
    )
