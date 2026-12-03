"""Typed evidence boundary between candidate sources, fusion and selection.

Every source emits :class:`EvidenceRecord` objects with a *within-source* score; fusion
uses ranks only (reciprocal rank fusion), so raw cosines, structural scores and model
scores are never averaged as if they shared a scale. Optional channels (structure,
generative) report an explicit :class:`ChannelStatus`; a missing, failed or ineligible
channel is never encoded as evidence of absence and leaves the standard path unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from zipfile import BadZipFile

import numpy as np

from protloom.config import MethodConfig
from protloom.data.artifacts import (
    ArtifactError,
    GenerativeCatalog,
    StructureEvidence,
    load_generative_catalog,
    load_structure_evidence,
)
from protloom.data.snapshots import Snapshot
from protloom.schemas import CandidateOrigin, ChannelReport, ChannelStatus

log = logging.getLogger(__name__)

SCORE_KINDS = {
    CandidateOrigin.NEIGHBOR: "similarity_weighted_neighbor_support",
    CandidateOrigin.PROTOTYPE: "leave_out_prototype_cosine",
    CandidateOrigin.RELATIONSHIP: "smoothed_conditional_probability",
    CandidateOrigin.STRUCTURE: "structural_neighbor_support",
    CandidateOrigin.GENERATIVE: "generative_prototype_cosine",
}


@dataclass(frozen=True)
class EvidenceRecord:
    source: CandidateOrigin
    col: int
    go_id: str
    score: float  # comparable only within the same source
    rank: int  # 1-based rank within the source
    source_version: str | None = None
    support: tuple[str, ...] = ()  # provenance identifiers (accessions, terms, artifacts)
    limitations: tuple[str, ...] = ()

    @property
    def score_kind(self) -> str:
        return SCORE_KINDS[self.source]

    @property
    def experimental(self) -> bool:
        return self.source == CandidateOrigin.GENERATIVE


@dataclass
class OptionalEvidence:
    """Optional channels resolved once per request against the pinned snapshot."""

    structure: StructureEvidence | None = None
    generative: GenerativeCatalog | None = None
    reports: dict[CandidateOrigin, ChannelReport] = field(default_factory=dict)


def _cached(snapshot: Snapshot, key: tuple, loader):
    cache = snapshot.artifact_cache
    if key not in cache:
        cache[key] = loader()
    return cache[key]


def resolve_optional_evidence(
    snapshot: Snapshot,
    method: MethodConfig,
    *,
    retrospective: bool = False,
    generative_requested: bool = False,
    generative_allowed: bool = False,
) -> OptionalEvidence:
    """Load and validate optional artifacts; never raises for unavailable evidence."""
    out = OptionalEvidence()
    cfg = method.structure
    if not cfg.enabled:
        out.reports[CandidateOrigin.STRUCTURE] = ChannelReport(
            source=CandidateOrigin.STRUCTURE, status=ChannelStatus.DISABLED
        )
    elif cfg.artifact is None:
        out.reports[CandidateOrigin.STRUCTURE] = ChannelReport(
            source=CandidateOrigin.STRUCTURE,
            status=ChannelStatus.UNAVAILABLE,
            reason="No structure artifact configured",
        )
    else:
        key = (
            "structure",
            retrospective,
            cfg.artifact,
            cfg.min_probability,
            cfg.min_alignment_tm,
            cfg.min_coverage,
        )
        try:
            out.structure = _cached(
                snapshot,
                key,
                lambda: load_structure_evidence(
                    snapshot,
                    cfg.artifact or "",
                    retrospective=retrospective,
                    min_probability=cfg.min_probability,
                    min_alignment_tm=cfg.min_alignment_tm,
                    min_coverage=cfg.min_coverage,
                ),
            )
            out.reports[CandidateOrigin.STRUCTURE] = ChannelReport(
                source=CandidateOrigin.STRUCTURE,
                status=ChannelStatus.AVAILABLE,
                version=cfg.artifact,
            )
        except (
            ArtifactError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            BadZipFile,
        ) as exc:
            log.warning("structure artifact %s unavailable: %s", cfg.artifact, exc)
            out.reports[CandidateOrigin.STRUCTURE] = ChannelReport(
                source=CandidateOrigin.STRUCTURE,
                status=ChannelStatus.UNAVAILABLE,
                version=cfg.artifact,
                reason="Structure artifact failed validation",
            )

    gen = method.generative
    if not generative_requested:
        status, reason = ChannelStatus.DISABLED, None
    elif not generative_allowed:
        status, reason = ChannelStatus.DISABLED, "Not enabled on this deployment"
    elif gen.artifact is None:
        status, reason = ChannelStatus.UNAVAILABLE, "No validated generative evidence artifact"
    else:
        try:
            out.generative = _cached(
                snapshot,
                ("generative", gen.artifact, retrospective),
                lambda: load_generative_catalog(
                    snapshot, gen.artifact or "", retrospective=retrospective
                ),
            )
            status, reason = ChannelStatus.AVAILABLE, None
        except (
            ArtifactError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            BadZipFile,
        ) as exc:
            log.warning("generative artifact %s unavailable: %s", gen.artifact, exc)
            status, reason = ChannelStatus.UNAVAILABLE, "Generative artifact failed validation"
    out.reports[CandidateOrigin.GENERATIVE] = ChannelReport(
        source=CandidateOrigin.GENERATIVE,
        status=status,
        reason=reason,
        version=gen.artifact if status == ChannelStatus.AVAILABLE else None,
    )
    return out


def structure_quality(scores: np.ndarray, top: int = 5) -> float:
    """Query-level structural evidence quality in [0, 1]: mean of the top scores."""
    if scores.size == 0:
        return 0.0
    return float(np.clip(np.sort(scores)[::-1][:top].mean(), 0.0, 1.0))
