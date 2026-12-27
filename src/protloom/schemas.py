"""Public, validated contracts shared by the engine, the MCP adapter and the UI.

Bump :data:`SCHEMA_VERSION` on any breaking change; the UI validates against it.
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from protloom.ontology import GO_ID, Aspect, EvidenceGroup

SCHEMA_VERSION = "1.1"

ACCESSION = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$"
)
#: The 20 standard residues plus the ambiguity/rare codes ProtT5 preprocessing maps to X.
SEQUENCE_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYXBZUO")


class Status(StrEnum):
    OK = "ok"
    INVALID_INPUT = "invalid_input"
    AMBIGUOUS_IDENTITY = "ambiguous_identity"
    NOT_FOUND = "not_found"
    UNSUPPORTED_SEQUENCE = "unsupported_sequence"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    INCOMPLETE_DATA = "incomplete_data"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    MODEL_UNAVAILABLE = "model_unavailable"
    NOT_READY = "not_ready"
    CAPACITY_EXHAUSTED = "capacity_exhausted"
    TIMEOUT = "timeout"
    UNAUTHORIZED = "unauthorized"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


def normalize_sequence(raw: str) -> str:
    """Normalize one amino-acid sequence (optionally with a single FASTA header).

    Raises ``ValueError`` for multiple records, empty input or characters outside the
    accepted alphabet. Never truncates.
    """
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    headers = [i for i, line in enumerate(lines) if line.startswith(">")]
    if len(headers) > 1:
        raise ValueError("Only a single sequence is accepted; found multiple FASTA records")
    if headers and headers[0] != 0:
        raise ValueError("FASTA header must precede the sequence")
    body = "".join(lines[1:] if headers else lines)
    sequence = re.sub(r"\s+", "", body).upper().rstrip("*")
    if not sequence:
        raise ValueError("Sequence is empty")
    invalid = sorted(set(sequence) - SEQUENCE_ALPHABET)
    if invalid:
        raise ValueError(f"Sequence contains unsupported characters: {''.join(invalid)}")
    return sequence


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


class ProteinQuery(_Contract):
    """Exactly one of ``accession``, ``name`` or ``sequence``."""

    accession: str | None = Field(None, description="UniProtKB accession, e.g. P69905")
    name: str | None = Field(None, max_length=200, description="Protein or gene name")
    organism: str | None = Field(
        None, max_length=200, description="Organism name or NCBI taxon ID (with name)"
    )
    sequence: str | None = Field(None, description="One amino-acid sequence (plain or FASTA)")
    assumptions: list[str] = Field(
        default_factory=list, description="GO IDs the user assumes true for this analysis"
    )
    aspects: list[Aspect] = Field(default_factory=lambda: list(Aspect))
    limit: int = Field(20, ge=1, le=50)
    generative_enrichment: bool = Field(
        False,
        description="Include available vetted experimental functional evidence (optional; "
        "standard analysis is returned if unavailable)",
    )

    @field_validator("accession")
    @classmethod
    def _accession(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().upper()
        if not ACCESSION.match(value):
            raise ValueError("Not a valid UniProtKB accession")
        return value

    @field_validator("name", "organism")
    @classmethod
    def _text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        return value or None

    @field_validator("sequence")
    @classmethod
    def _sequence(cls, value: str | None) -> str | None:
        return None if value is None else normalize_sequence(value)

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, value: list[str]) -> list[str]:
        cleaned = [v.strip().upper() for v in value if v.strip()]
        bad = [v for v in cleaned if not GO_ID.match(v)]
        if bad:
            raise ValueError(f"Malformed GO identifiers: {', '.join(bad[:5])}")
        return list(dict.fromkeys(cleaned))

    @field_validator("aspects")
    @classmethod
    def _aspects(cls, value: list[Aspect]) -> list[Aspect]:
        if not value:
            raise ValueError("At least one aspect is required")
        return [a for a in Aspect if a in set(value)]

    @model_validator(mode="after")
    def _one_identifier(self) -> Self:
        given = [x for x in (self.accession, self.name, self.sequence) if x]
        if len(given) != 1:
            raise ValueError("Provide exactly one of accession, name or sequence")
        if self.organism and not self.name:
            raise ValueError("organism is only used together with name")
        return self


class ResolutionStatus(StrEnum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    SEQUENCE_ONLY = "sequence_only"


class ProteinCandidate(_Contract):
    accession: str
    entry_name: str | None = None
    protein_name: str | None = None
    gene: str | None = None
    organism: str | None = None
    taxon_id: int | None = None
    length: int | None = None
    reviewed: bool | None = None


class ResolvedProtein(_Contract):
    status: ResolutionStatus
    accession: str | None = None
    display_name: str
    organism: str | None = None
    taxon_id: int | None = None
    length: int | None = None
    source: Literal["live", "snapshot", "user_sequence"]
    candidates: list[ProteinCandidate] = Field(default_factory=list)


class AnnotationOrigin(StrEnum):
    ASSERTED = "asserted"
    INHERITED = "inherited"
    USER_ASSUMPTION = "user_assumption"


class Annotation(_Contract):
    go_id: str
    name: str
    aspect: Aspect
    origin: AnnotationOrigin
    evidence_code: str | None = None
    evidence_group: EvidenceGroup | None = None
    relation: str | None = None
    negated: bool = False
    reference: str | None = None
    assigned_by: str | None = None
    date: str | None = None
    source: Literal["live", "snapshot", "user"]
    used_as_knowledge: bool = Field(
        description="Whether the annotation entered the knowledge state K under the policy"
    )


class CandidateOrigin(StrEnum):
    """Evidence source kinds at the candidate boundary."""

    NEIGHBOR = "neighbor"
    PROTOTYPE = "prototype"
    RELATIONSHIP = "relationship"
    STRUCTURE = "structure"  # optional, research-first
    GENERATIVE = "generative"  # optional, vetted artifacts only


OPTIONAL_SOURCES = frozenset({CandidateOrigin.STRUCTURE, CandidateOrigin.GENERATIVE})


class ChannelStatus(StrEnum):
    DISABLED = "disabled"
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    INELIGIBLE = "ineligible"
    BUDGET_BLOCKED = "budget_blocked"
    FAILED = "failed"


class ChannelReport(_Contract):
    source: CandidateOrigin
    status: ChannelStatus
    version: str | None = None
    candidates: int = 0
    reason: str | None = None


class EvidenceStatus(_Contract):
    """Requested vs effective analysis mode and optional evidence channel states."""

    requested_mode: Literal["standard", "generative_enrichment"] = "standard"
    effective_mode: Literal["standard", "generative_enrichment"] = "standard"
    generative_capability: bool = False
    channels: list[ChannelReport] = Field(default_factory=list)


class EvidenceSummary(_Contract):
    """Support from an optional evidence source for one predicted term."""

    source: CandidateOrigin
    score: float
    score_kind: str
    version: str | None = None
    support: list[str] = Field(default_factory=list)
    experimental: bool = False
    limitations: list[str] = Field(default_factory=list)


class SupportingNeighbor(_Contract):
    source: Literal["sequence", "annotation"] = "sequence"
    accession: str
    similarity: float
    evidence_codes: list[str] = Field(default_factory=list)


class PredictionEvidence(_Contract):
    eligible_positives: int | None = None
    taxon_decision: Literal["compatible", "incompatible", "unknown"] = "unknown"
    origins: dict[CandidateOrigin, int] = Field(
        default_factory=dict, description="Candidate source -> rank within that source"
    )
    neighbors: list[SupportingNeighbor] = Field(default_factory=list)
    prototype_support: int | None = None
    prototype_similarity: float | None = None
    related_known_term: str | None = None
    additional: list[EvidenceSummary] = Field(default_factory=list)


class Prediction(_Contract):
    go_id: str
    name: str
    aspect: Aspect
    score: float = Field(ge=0, le=1)
    raw_score: float | None = Field(None, ge=0, le=1)
    transfer_score: float | None = Field(None, ge=0, le=1)
    mlp_score: float | None = Field(None, ge=0, le=1)
    tabicl_score: float | None = Field(None, ge=0, le=1)
    neighbor_score: float | None = Field(None, ge=0, le=1)
    annotation_score: float | None = Field(None, ge=0, le=1)
    score_kind: Literal["model_score"] = "model_score"
    propagated: bool = False
    rank: int = Field(ge=1)
    evidence: PredictionEvidence
    limitations: list[str] = Field(default_factory=list)


class AspectOutcome(StrEnum):
    PREDICTED = "predicted"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    NO_CANDIDATES = "no_candidates"


class ContextSummary(_Contract):
    policy: str
    budget: int
    rows: int
    positives: int
    negatives: int
    pool_rows: dict[str, int]
    knowledge_scalar: float
    similarity_scalar: float
    knowledge_category: Literal["NK", "LK", "PK"]
    candidates: int
    unsupported_candidates: int
    shortages: list[str] = Field(default_factory=list)
    selector: dict = Field(default_factory=dict)
    candidate_sources: dict[str, int] = Field(
        default_factory=dict, description="Final candidates contributed by each source"
    )


class AspectPredictions(_Contract):
    aspect: Aspect
    mlp_head: str | None = None
    outcome: AspectOutcome
    predictions: list[Prediction] = Field(default_factory=list)
    context: ContextSummary | None = None
    message: str | None = None


class Versions(_Contract):
    schema_version: str = SCHEMA_VERSION
    snapshot_id: str
    snapshot_cutoff: str | None = None
    snapshot_created_at: str | None = None
    uniprot_release: str | None = None
    snapshot_kind: Literal["production", "research", "synthetic_fixture", "real_subset"]
    method_fingerprint: str | None = None
    model_bundle: str | None = None
    selection_policy: str | None = None
    model: str | None = None
    encoder: str | None = None


class AnnotationCount(_Contract):
    total: int
    experimental: int


class AnalysisResult(_Contract):
    status: Status
    message: str | None = None
    protein: ResolvedProtein | None = None
    known_annotations: list[Annotation] = Field(default_factory=list)
    annotation_counts: dict[Aspect, AnnotationCount] | None = None
    assumptions: list[Annotation] = Field(default_factory=list)
    rejected_assumptions: list[str] = Field(default_factory=list)
    predictions: list[AspectPredictions] = Field(default_factory=list)
    versions: Versions | None = None
    evidence: EvidenceStatus = Field(default_factory=EvidenceStatus)
    annotation_source: Literal["live", "snapshot", "unavailable", "none"] = "none"
    lookup_time: datetime | None = None
    warnings: list[str] = Field(default_factory=list)
    timing_ms: dict[str, float] = Field(default_factory=dict)


class TermChange(_Contract):
    go_id: str
    name: str
    aspect: Aspect
    change: Literal["new", "removed", "changed", "unchanged", "now_known"]
    before_score: float | None = None
    after_score: float | None = None
    before_rank: int | None = None
    after_rank: int | None = None


class ComparisonResult(_Contract):
    status: Status
    message: str | None = None
    before: AnalysisResult | None = None
    after: AnalysisResult | None = None
    added_assumptions: list[str] = Field(default_factory=list)
    changes: list[TermChange] = Field(default_factory=list)
    comparable: bool = False


def error_result(status: Status, message: str) -> AnalysisResult:
    return AnalysisResult(status=status, message=message)
