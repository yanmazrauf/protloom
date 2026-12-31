"""Validated configuration.

Scientific parameters live in :class:`MethodConfig` (versioned TOML files under
``configs/``; the model defaults mirror ``configs/method.toml``). Operational settings,
secrets and cloud gates come from the environment through :class:`RuntimeSettings`.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FEATURE_VERSION = "pair-features-v2"
TRANSFER_TEMPERATURE = 0.04
ANNOTATION_POWER = 4
WHITENING_RIDGE = 0.0004
WHITENED_TEMPERATURE = 0.125


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class EvidenceConfig(_Frozen):
    positive_policy: Literal["experimental", "experimental_curated"] = "experimental"


class CandidateConfig(_Frozen):
    neighbors: int = Field(128, ge=1, le=1024)
    per_source: int = Field(64, ge=1, le=512)
    max_per_aspect: int = Field(128, ge=1, le=512)
    rrf_k: int = Field(60, ge=0)
    min_prototype_support: int = Field(3, ge=1)
    min_cooccurrence_support: int = Field(3, ge=1)
    cooccurrence_smoothing: float = Field(1.0, ge=0)


class SelectionPolicy(StrEnum):
    ADAPTIVE = "adaptive"
    FUNCTION_CONDITIONED = "function_conditioned"
    FIXED = "fixed"
    NEAREST = "nearest"


class ContextConfig(_Frozen):
    policy: SelectionPolicy = SelectionPolicy.ADAPTIVE
    objective: Literal["legacy", "mmr", "adaptive_redundancy", "coverage", "fixed_coverage"] = (
        "legacy"
    )
    lambda_max: float = Field(0.25, ge=0, le=1)
    mu_max: float = Field(0.25, ge=0, le=1)
    budget: int = Field(256, ge=16, le=4096)
    negative_ratio: float = Field(1.0, gt=0, le=10)
    per_protein_cap: int = Field(16, ge=1)
    min_rows_per_class: int = Field(8, ge=1)
    min_function_share: float = Field(0.1, ge=0, lt=1)
    evidence_weight: float = Field(0.3, ge=0)
    annotation_pool_terms: int = Field(8, ge=1)
    annotation_pool_proteins: int = Field(128, ge=1)
    function_pool_positives: int = Field(8, ge=1)
    function_pool_unlabeled: int = Field(8, ge=0)
    pu_bags: int = Field(1, ge=1, le=16)


class FeatureConfig(_Frozen):
    pca_components: int = Field(32, ge=0, le=256)
    neighbor_feature_k: int = Field(32, ge=1, le=1024)


class ModelConfig(_Frozen):
    checkpoint: str = "tabicl-classifier-v2-20260212.ckpt"
    #: LFS SHA-256 of the checkpoint in Hugging Face repo ``jingang/TabICL`` (110368038 B).
    checkpoint_sha256: str = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    n_estimators: int = Field(2, ge=1, le=32)
    batch_size: int = Field(2, ge=1)


class StructureConfig(_Frozen):
    """Optional structural evidence (research-first; off by default).

    ``weight`` is the convex weight λ of normalized structural support in the relevance
    score (``fixed``) or its maximum, scaled by the query's structural evidence quality
    (``adaptive``). λ = 0 or an unavailable channel reproduces the standard path.
    """

    enabled: bool = False
    artifact: str | None = None  # version directory under <root>/artifacts/structure/
    integration: Literal["fixed", "adaptive"] = "fixed"
    weight: float = Field(0.0, ge=0, le=1)
    min_probability: float = Field(0.5, ge=0, le=1)
    min_alignment_tm: float = Field(0.5, ge=0, le=1)
    min_coverage: float = Field(0.5, ge=0, le=1)
    max_neighbors: int = Field(32, ge=1, le=512)


class GenerativeConfig(_Frozen):
    """Optional vetted generative evidence (research extension; fail-closed).

    Used only when the deployment enables the capability, the request asks for it and a
    validated catalog artifact exists. Contributes candidates only (never labels or
    features), within the existing per-source and total candidate limits.
    """

    artifact: str | None = None  # version directory under <root>/artifacts/generative/
    max_terms: int = Field(16, ge=1, le=128)
    min_cosine: float = Field(0.0, ge=-1, le=1)


class LimitConfig(_Frozen):
    max_sequence_length: int = Field(4000, ge=16)
    min_sequence_length: int = Field(16, ge=1)
    max_results: int = Field(50, ge=1, le=200)
    max_assumptions: int = Field(25, ge=0, le=200)


class MethodConfig(_Frozen):
    seed: int = 0
    evidence: EvidenceConfig = EvidenceConfig()
    candidates: CandidateConfig = CandidateConfig()
    context: ContextConfig = ContextConfig()
    features: FeatureConfig = FeatureConfig()
    model: ModelConfig = ModelConfig()
    limits: LimitConfig = LimitConfig()
    structure: StructureConfig = StructureConfig()
    generative: GenerativeConfig = GenerativeConfig()

    @classmethod
    def from_toml(cls, path: Path) -> MethodConfig:
        with path.open("rb") as handle:
            return cls.model_validate(tomllib.load(handle))

    def transfer_fingerprint(self) -> str:
        """Settings that affect the transfer component."""
        settings = {
            "neighbors": self.candidates.neighbors,
            "temperature": TRANSFER_TEMPERATURE,
            "annotation_power": ANNOTATION_POWER,
            "evidence": self.evidence.positive_policy,
            "ranking": "whitened-if-aspect-unknown-else-mean-annotated-cosine-simgic",
            "ridge": WHITENING_RIDGE,
            "whitened_temperature": WHITENED_TEMPERATURE,
        }
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]

    def fingerprint(self) -> str:
        """Full settings for reference builds and tabular research runs."""
        payload = json.dumps(
            {
                "features": FEATURE_VERSION,
                "ranking": f"mean-tabicl-sequence-jaccard-{TRANSFER_TEMPERATURE}",
                "settings": self.model_dump(mode="json"),
            },
            sort_keys=True,
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


class Environment(StrEnum):
    LOCAL = "local"
    RESEARCH = "research"
    PRODUCTION = "production"


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


class RuntimeSettings(_Frozen):
    """Operational settings read from ``PROTLOOM_*`` environment variables.

    Every costly or public capability is off unless explicitly enabled.
    """

    environment: Environment = Environment.LOCAL
    reference_root: Path | None = None
    model_dir: Path | None = None
    method_config: Path | None = None
    live_providers: bool = True
    prediction_enabled: bool = False
    public_serving: bool = False
    generative_enrichment: bool = False  # deployment capability gate (default off)
    access_token: str | None = Field(default=None, repr=False)
    max_concurrent_predictions: int = Field(1, ge=1, le=8)
    requests_per_minute: int = Field(6, ge=1)
    request_timeout_s: float = Field(120.0, gt=0)

    @field_validator("access_token")
    @classmethod
    def _token_strength(cls, value: str | None) -> str | None:
        if value is not None and len(value) < 32:
            raise ValueError("PROTLOOM_ACCESS_TOKEN must be at least 32 characters")
        return value

    @classmethod
    def from_env(cls) -> RuntimeSettings:
        env = os.environ
        environment = Environment(env.get("PROTLOOM_ENV", Environment.LOCAL))
        values: dict[str, object] = {
            "environment": environment,
            "live_providers": environment != Environment.RESEARCH
            and env.get("PROTLOOM_LIVE_PROVIDERS", "1") != "0",
            "prediction_enabled": _flag("PROTLOOM_PREDICTION_ENABLED"),
            "public_serving": _flag("PROTLOOM_PUBLIC_SERVING"),
            "generative_enrichment": _flag("PROTLOOM_GENERATIVE_ENRICHMENT"),
        }
        for key, name in [
            ("reference_root", "PROTLOOM_REFERENCE_ROOT"),
            ("model_dir", "PROTLOOM_MODEL_DIR"),
            ("method_config", "PROTLOOM_METHOD_CONFIG"),
            ("access_token", "PROTLOOM_ACCESS_TOKEN"),
            ("max_concurrent_predictions", "PROTLOOM_MAX_CONCURRENT_PREDICTIONS"),
            ("requests_per_minute", "PROTLOOM_REQUESTS_PER_MINUTE"),
            ("request_timeout_s", "PROTLOOM_REQUEST_TIMEOUT_S"),
        ]:
            if env.get(name):
                values[key] = env[name]
        return cls.model_validate(values)

    def load_method_config(self) -> MethodConfig:
        return MethodConfig.from_toml(self.method_config) if self.method_config else MethodConfig()
