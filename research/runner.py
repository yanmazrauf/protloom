"""Config-driven, resumable experiment runner over the production scientific engine.

Research mode loads an explicit snapshot directory (never ``active_version.json``),
constructs no live biological provider and refuses product snapshots. Every target and
method yields either predictions or a recorded failure; nothing is skipped silently.

Usage::

    uv run --extra model --group research python -m research.runner \
        --config research/configs/pilot.toml [--evaluate]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
import tomllib
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

import protloom
from protloom.config import MethodConfig, SelectionPolicy
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.predictor import ModelUnavailableError, Scorer, TabICLScorer
from protloom.ontology import Aspect, OntologyError
from protloom.schemas import AspectOutcome
from research.baselines.methods import LightGBMBaseline, frequency, knn, read_external
from research.datasets.benchmark import load_benchmark
from research.run_artifacts import ProgressEntry, RunArtifacts, write_json

POLICY_METHODS = {p.value: p for p in SelectionPolicy}
OBJECTIVES = {"mmr", "adaptive_redundancy", "coverage", "fixed_coverage"}
POLICY_METHODS.update(dict.fromkeys(OBJECTIVES, SelectionPolicy.ADAPTIVE))
BASELINES = {"frequency", "knn", "knn_candidates", "lightgbm"}
REPO_ROOT = Path(__file__).resolve().parents[1]
MODIFIERS = {"structure-fixed", "structure-adaptive", "generative"}


@dataclass(frozen=True)
class MethodSpec:
    """``<policy>[+structure-fixed|+structure-adaptive][+generative]`` or a baseline name.

    Modifiers add optional evidence to the *same* engine, candidate limits, feature schema
    and context budget, so arms differ only in the evidence made available.
    """

    name: str
    base: str
    structure: str | None = None  # "fixed" | "adaptive"
    generative: bool = False

    @property
    def is_policy(self) -> bool:
        return self.base in POLICY_METHODS

    @classmethod
    def parse(cls, name: str) -> MethodSpec:
        base, *mods = name.split("+")
        unknown = set(mods) - MODIFIERS
        if unknown:
            raise ValueError(f"Unknown method modifiers in {name!r}: {sorted(unknown)}")
        if mods and base not in POLICY_METHODS:
            raise ValueError(f"Evidence modifiers apply to TabICL policies only: {name!r}")
        structures = [m.split("-", 1)[1] for m in mods if m.startswith("structure-")]
        if len(structures) > 1:
            raise ValueError(f"At most one structure modifier: {name!r}")
        return cls(name, base, structures[0] if structures else None, "generative" in mods)


class EvaluationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bootstrap: int = Field(0, ge=0, le=5000)
    seed: int = 0
    contrasts: list[tuple[str, str]] = [("adaptive", "fixed"), ("adaptive", "function_conditioned")]
    top_k: int = 10
    bootstrap_categories: list[str] = ["PK"]
    validation_run: Path | None = None  # completed independent development run
    precision_targets: list[float] = [0.5, 0.7, 0.9]


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    snapshot: Path
    targets: Path
    known: Path
    ground_truth: Path
    information_accretion: Path | None = None
    output: Path
    methods: list[str]
    aspects: list[Aspect] = list(Aspect)
    limit_proteins: int | None = None
    model_dir: Path | None = None
    lightgbm_pseudo_queries: int = 100
    external: dict[str, Path] = Field(default_factory=dict)
    method: dict = Field(default_factory=dict, description="MethodConfig overrides")
    structure: dict = Field(
        default_factory=dict, description="StructureConfig overrides for +structure-* arms"
    )
    retrospective_evidence: bool = False
    generative_artifact: str | None = None
    evaluation: EvaluationSettings = EvaluationSettings()

    def specs(self) -> list[MethodSpec]:
        return [MethodSpec.parse(m) for m in self.methods]

    def method_config(self, spec: MethodSpec) -> MethodConfig:
        """Base method config plus the optional evidence enabled by the arm."""
        raw = deepcopy(self.method)
        if spec.base in OBJECTIVES:
            raw["context"] = {**raw.get("context", {}), "objective": spec.base}
        if spec.structure:
            raw["structure"] = {**self.structure, "enabled": True, "integration": spec.structure}
        if spec.generative:
            raw["generative"] = {**raw.get("generative", {}), "artifact": self.generative_artifact}
        return MethodConfig.model_validate(raw)

    @classmethod
    def load(cls, path: Path, base: Path = REPO_ROOT) -> RunConfig:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
        config = cls.model_validate(raw)
        for key in (
            "snapshot",
            "targets",
            "known",
            "ground_truth",
            "information_accretion",
            "output",
            "model_dir",
        ):
            value = getattr(config, key)
            if value is not None and not value.is_absolute():
                setattr(config, key, (base / value).resolve())
        if config.evaluation.validation_run is not None:
            config.evaluation.validation_run = (base / config.evaluation.validation_run).resolve()
        config.external = {
            k: v if v.is_absolute() else (base / v).resolve() for k, v in config.external.items()
        }
        unknown = (
            {s.base for s in config.specs()}
            - set(POLICY_METHODS)
            - BASELINES
            - set(config.external)
        )
        if unknown:
            raise ValueError(f"Unknown methods: {sorted(unknown)}")
        return config


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607 - git from PATH, fixed arguments
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in (
        "protloom",
        "numpy",
        "faiss-cpu",
        "duckdb",
        "tabicl",
        "torch",
        "lightgbm",
        "cafaeval",
    ):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def run(
    config: RunConfig,
    scorer_factory: Callable[[], Scorer] | None = None,
    checkpoint: Callable[[], None] | None = None,
    checkpoint_every: int = 10,
) -> Path:
    """Run all targets × methods; ``checkpoint`` (e.g. a volume commit) is called every
    ``checkpoint_every`` targets so an interrupted run resumes from saved progress."""
    with closing(Snapshot(config.snapshot, verify=True)) as snapshot:
        return _run_snapshot(config, snapshot, scorer_factory, checkpoint, checkpoint_every)


def _source_fingerprint() -> str:
    """Identify mounted Python and method sources when Git is absent on Modal."""
    digest = hashlib.sha256()
    for package, directory in (
        ("protloom", Path(protloom.__file__).resolve().parent),
        ("research", Path(__file__).resolve().parent),
    ):
        for source in sorted(directory.rglob("*.py")):
            name = source.relative_to(directory).as_posix()
            digest.update(f"{package}/{name}:{sha256_file(source)}\n".encode())
    return digest.hexdigest()


def _run_snapshot(
    config: RunConfig,
    snapshot: Snapshot,
    scorer_factory: Callable[[], Scorer] | None,
    checkpoint: Callable[[], None] | None,
    checkpoint_every: int,
) -> Path:
    if snapshot.manifest.kind not in {"research", "synthetic_fixture"}:
        raise ValueError("Research runs require a research or synthetic_fixture snapshot")
    method_cfg = MethodConfig.model_validate(config.method)
    benchmark = load_benchmark(config.targets, config.known, config.ground_truth)
    targets = benchmark.targets[: config.limit_proteins]
    out = config.output
    specs = {s.name: s for s in config.specs()}
    code_commit = _git_commit()
    source_sha256 = _source_fingerprint()
    identity = {
        "config": config.model_dump(mode="json", exclude={"evaluation"}),
        "snapshot": sha256_file(config.snapshot / "manifest.json"),
        "inputs": {
            str(path): sha256_file(path)
            for path in [
                config.targets,
                config.ground_truth,
                config.known,
                *config.external.values(),
            ]
            if path.exists()
        },
        "arm_methods": {s.name: config.method_config(s).fingerprint() for s in specs.values()},
        "commit": code_commit,
        "source_sha256": source_sha256,
    }
    artifacts = RunArtifacts(out, config.methods, identity)

    scorer: Scorer | None = None
    model_identity = None
    model_error = None
    if any(s.is_policy for s in specs.values()):
        try:
            scorer = (scorer_factory or _tabicl_factory(config, method_cfg))()
            model_identity = getattr(scorer, "identity", "injected-test-scorer")
        except ModelUnavailableError as exc:
            model_error = str(exc)
    engine = Engine(snapshot, method_cfg, scorer or _unavailable)
    arm_engines = {
        s.name: Engine(
            snapshot,
            config.method_config(s),
            scorer or _unavailable,
            generative_allowed=s.generative,
            retrospective=config.retrospective_evidence,
        )
        for s in specs.values()
        if s.is_policy
    }

    lightgbm = None
    training = {}
    if "lightgbm" in config.methods:
        lightgbm = LightGBMBaseline(engine, config.lightgbm_pseudo_queries, method_cfg.seed)
        lightgbm.fit(set(benchmark.targets))
        training = {"seconds": lightgbm.training_seconds, "rows": lightgbm.training_rows}
    external = {name: read_external(path, name) for name, path in config.external.items()}

    started = datetime.now(UTC).isoformat(timespec="seconds")
    for index, protein in enumerate(targets, start=1):
        remaining = [name for name in config.methods if (name, protein) not in artifacts.completed]
        if not remaining:
            continue
        query, reason = _query(
            snapshot, benchmark.known.get(protein, set()), protein, config.aspects
        )
        for name in remaining:
            spec = specs[name]
            start = time.perf_counter()
            scores = None
            origins = None
            channels: dict[str, str] = {}
            contexts: dict = {}
            if query is None:
                status = reason
            elif spec.is_policy and model_error:
                status = "model_unavailable"
            else:
                try:
                    if spec.is_policy:
                        scores, origins, channels, contexts = _policy_scores(
                            spec, arm_engines[name], query
                        )
                    else:
                        scores = _scores(name, engine, query, config.aspects, lightgbm, external)
                except ModelUnavailableError:
                    status = "model_unavailable"
                else:
                    status = "ok" if scores else "no_predictions"
            entry: ProgressEntry = {
                "method": name,
                "protein": protein,
                "status": status,
                "n": len(scores) if scores is not None else 0,
                "seconds": round(time.perf_counter() - start, 4),
            }
            if channels:
                entry["channels"] = channels
                entry["contexts"] = contexts
            artifacts.record(entry, scores, origins)
        if checkpoint is not None and index % checkpoint_every == 0:
            checkpoint()

    _write_manifest(
        artifacts,
        config,
        snapshot,
        method_cfg,
        model_identity,
        model_error,
        training,
        started,
        targets,
        code_commit,
        source_sha256,
    )
    return out


def _tabicl_factory(config: RunConfig, method: MethodConfig) -> Callable[[], Scorer]:
    def factory() -> Scorer:
        if config.model_dir is None:
            raise ModelUnavailableError("model_dir is not configured")
        return TabICLScorer.from_config(config.model_dir, method)

    return factory


def _unavailable(*_args: object) -> np.ndarray:
    raise ModelUnavailableError("No model scorer available for this run")


def _query(
    snapshot: Snapshot, known: set[str], protein: str, aspects: list[Aspect]
) -> tuple[EngineQuery | None, str]:
    record = snapshot.store.protein_by_identifier(protein)
    if record is None:
        return None, "not_in_snapshot"
    if record.vector_row is None:
        return None, "missing_embedding"
    terms = []
    for go_id in sorted(known):
        try:
            terms.append(KnownTerm(snapshot.ontology.canonical(go_id), 1.0))
        except OntologyError:
            continue
    return EngineQuery(
        vector=snapshot.vectors.vectors(np.asarray([record.vector_row]))[0],
        sequence=snapshot.store.sequence(record.protein_id),
        aspects=aspects,
        known=terms,
        accession=record.accession,
        taxon_id=record.organism_id,
        limit=None,
    ), "ok"


def _policy_scores(
    spec: MethodSpec, engine: Engine, query: EngineQuery
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, str], dict]:
    """Scores, candidate origins per term and optional channel statuses for one arm."""
    if spec.generative:
        query = replace(query, generative_enrichment=True)
    result = engine.predict(query, POLICY_METHODS[spec.base])
    scores: dict[str, float] = {}
    for aspect in result.aspects:
        if aspect.outcome == AspectOutcome.PREDICTED:
            for p in aspect.predictions:
                scores[p.go_id] = p.score
    channels = {c.source.value: c.status.value for c in result.channels}
    contexts = {
        a.aspect.value: a.context.model_dump(mode="json") if a.context else None
        for a in result.aspects
    }
    for aspect in result.aspects:
        if aspect.context:
            contexts[aspect.aspect.value]["tabicl"] = {
                p.go_id: p.tabicl_score
                for p in aspect.predictions
                if p.go_id in result.candidate_origins and p.tabicl_score is not None
            }
    return scores, result.candidate_origins, channels, contexts


def _scores(
    name: str,
    engine: Engine,
    query: EngineQuery,
    aspects: list[Aspect],
    lightgbm: LightGBMBaseline | None,
    external: dict,
) -> dict[str, float]:
    scores: dict[str, float] = {}
    if name in external:
        return external[name].get(query.accession or "", {})
    for aspect in aspects:
        if name == "frequency":
            scores.update(frequency(engine, query, aspect))
        elif name == "knn":
            scores.update(knn(engine, query, aspect))
        elif name == "knn_candidates":
            scores.update(knn(engine, query, aspect, restrict_to_candidates=True))
        elif name == "lightgbm" and lightgbm is not None:
            scores.update(lightgbm(engine, query, aspect))
    return scores


def _write_manifest(
    artifacts: RunArtifacts,
    config: RunConfig,
    snapshot: Snapshot,
    method: MethodConfig,
    model_identity: str | None,
    model_error: str | None,
    training: dict,
    started: str,
    targets: list[str],
    code_commit: str | None,
    source_sha256: str,
) -> None:
    status_counts: dict[str, dict[str, int]] = {}
    seconds: dict[str, float] = {}
    for entry in artifacts.entries:
        counts = status_counts.setdefault(entry["method"], {})
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        seconds[entry["method"]] = seconds.get(entry["method"], 0.0) + entry["seconds"]
    manifest = {
        "name": config.name,
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config.model_dump(mode="json"),
        "method_config": method.model_dump(mode="json"),
        "method_fingerprint": method.fingerprint(),
        "code_commit": code_commit,
        "source_sha256": source_sha256,
        "snapshot": {
            "id": snapshot.id,
            "kind": snapshot.manifest.kind,
            "cutoff": snapshot.manifest.cutoff,
            "artifacts": snapshot.manifest.artifacts,
        },
        "model": model_identity,
        "model_error": model_error,
        "lightgbm_training": training,
        "targets": len(targets),
        "status_counts": status_counts,
        "method_seconds": {k: round(v, 3) for k, v in seconds.items()},
        "versions": _versions(),
    }
    write_json(artifacts.root / "run.json", manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="research.runner",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args(argv)
    config = RunConfig.load(args.config)
    out = run(config)
    print(f"predictions written to {out}")
    if args.evaluate:
        from research.evaluation import evaluate_run

        print(json.dumps(evaluate_run(out, config), indent=2))


if __name__ == "__main__":
    main()
