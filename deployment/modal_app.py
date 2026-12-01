"""Modal deployment: CPU MCP endpoint, on-demand inference worker and gated operations.

Nothing here runs automatically; every command is started by the owner (see
``deployment/cloud.ps1`` and ``docs/runbook.md``):

    uv run modal run deployment/modal_app.py --action readiness
    uv run modal run deployment/modal_app.py --action build-snapshot --subset yeast --confirm-budget
    uv run modal deploy deployment/modal_app.py

Costly actions refuse to start without ``--confirm-budget``, which the owner passes only
after checking the usable credit and workspace limits in the Modal dashboard. A local
flag is not a billing cap.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "protloom"
VOLUME_NAME = "protloom-data"
SECRET_NAME = "protloom-runtime"  # noqa: S105 - name of a Modal secret, not a value
DATA = "/data"
REPO = Path(__file__).resolve().parents[1]
UI_HTML = REPO / "src" / "protloom" / "mcp" / "static" / "analysis.html"

# Candidate resources; replace with profiled values before public use (spec §7.1).
WORKER_GPU = os.environ.get("PROTLOOM_WORKER_GPU", "L4") or None
WORKER_CPU, WORKER_MEMORY_MB, WORKER_TIMEOUT_S = 4.0, 16384, 300
PILOT_GPU, PILOT_TIMEOUT_S = "L4", 6 * 3600

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)
runtime = modal.Secret.from_name(SECRET_NAME)

_IGNORE = ["**/__pycache__/**", "**/*.pyc"]
_base = modal.Image.debian_slim(python_version="3.12").env(
    {
        "PROTLOOM_ENV": "production",
        "PROTLOOM_REFERENCE_ROOT": DATA,
        "PROTLOOM_MODEL_DIR": f"{DATA}/models",
        "HF_HUB_OFFLINE": "1",
    }
)
# --no-default-groups: the images contain runtime dependencies only (no dev/research tools).
endpoint_image = (
    _base.uv_sync(str(REPO), frozen=True, extra_options="--no-default-groups")
    .add_local_python_source("protloom")
    .add_local_file(UI_HTML, "/root/protloom/mcp/static/analysis.html")
)
worker_image = _base.uv_sync(
    str(REPO), frozen=True, extras=["model"], extra_options="--no-default-groups"
).add_local_python_source("protloom")
ops_image = (
    _base.apt_install("git")
    .uv_sync(
        str(REPO),
        frozen=True,
        extras=["model"],
        groups=["research"],
        extra_options="--no-default-groups",
    )
    .env({"HF_HUB_OFFLINE": "0"})
    .add_local_python_source("protloom")
    .add_local_dir(REPO / "research", "/root/research", ignore=_IGNORE)
)


@app.cls(
    image=worker_image,
    gpu=WORKER_GPU,
    cpu=WORKER_CPU,
    memory=WORKER_MEMORY_MB,
    volumes={DATA: volume.read_only()},
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=WORKER_TIMEOUT_S,
    retries=0,
)
class Worker:
    @modal.enter()
    def load(self) -> None:
        from protloom.config import MethodConfig
        from protloom.service import SnapshotRegistry

        self.method = MethodConfig()
        self.registry = SnapshotRegistry(Path(DATA))

    @modal.method()
    def predict(self, payload: dict) -> dict:
        from protloom.data.snapshots import snapshot_path
        from protloom.engine.predictor import TabICLScorer
        from protloom.providers.prott5 import ProtT5Encoder
        from protloom.service import PredictionRequest, run_prediction

        request = PredictionRequest.model_validate(payload)
        if not snapshot_path(Path(DATA), request.snapshot_id).exists():
            volume.reload()  # a snapshot published after this container started
        m = self.method
        models = Path(DATA) / "models"

        def scorer():
            return TabICLScorer(
                models / m.model.checkpoint,
                n_estimators=m.model.n_estimators,
                batch_size=m.model.batch_size,
                seed=m.seed,
                expected_sha256=m.model.checkpoint_sha256,
            )

        response = run_prediction(
            request, self.registry, m, scorer, lambda: ProtT5Encoder(models / "prott5")
        )
        return response.model_dump(mode="json")


def _remote_backend():
    from protloom.service import PredictionRequest, PredictionResponse

    def backend(request: PredictionRequest) -> PredictionResponse:
        return PredictionResponse.model_validate(
            Worker().predict.remote(request.model_dump(mode="json"))
        )

    return backend


@app.function(
    image=endpoint_image,
    secrets=[runtime],
    volumes={DATA: volume.read_only()},
    cpu=1.0,
    memory=2048,
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=WORKER_TIMEOUT_S + 30,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def mcp():
    """Private MCP endpoint (single container, so the process-local rate limit holds)."""
    from protloom.mcp.server import create_app

    return create_app(backend=_remote_backend())


def _compatibility(sources: Path) -> dict | None:
    """Published-vs-runtime ProtT5 agreement on a deterministic sample (CPU)."""
    from protloom.data.preparation import SOURCE_FILES, H5Embeddings, iter_fasta
    from protloom.providers.prott5 import (
        ProtT5Encoder,
        compat_sample,
        compatibility_check,
        compatibility_verdict,
    )

    model_dir = Path(DATA) / "models" / "prott5"
    if not (model_dir / "config.json").exists():
        return None
    records = list(iter_fasta(sources / SOURCE_FILES["fasta"]))
    sequences = compat_sample(records, 48, 2000)
    published = H5Embeddings(sources / SOURCE_FILES["embeddings"]).load(sequences)
    result = compatibility_check(ProtT5Encoder(model_dir, device="cpu"), sequences, published, 2000)
    return {**result, "verdict": compatibility_verdict(result)}


def _sources(subset: str) -> Path:
    from protloom.data.preparation import download_sources

    # Always reconcile with the expected URLs: unchanged files are reused, files whose
    # source URL changed (or that are missing/corrupt) are downloaded again.
    sources = Path(DATA) / "sources" / subset
    download_sources(sources, subset)
    volume.commit()
    return sources


@app.function(
    image=ops_image,
    volumes={DATA: volume},
    cpu=4.0,
    memory=32768,
    max_containers=1,
    timeout=6 * 3600,
    retries=0,
)
def operate(action: str, subset: str = "yeast", snapshot_id: str = "", cutoff: str = "") -> dict:
    """Single-writer maintenance on the data volume. Commits only complete artifacts."""
    from dataclasses import asdict

    from protloom.config import MethodConfig
    from protloom.data import snapshots, sync
    from protloom.engine.predictor import download_checkpoint
    from protloom.ontology import Ontology
    from protloom.providers.prott5 import download_model
    from research.datasets.benchmark import make_temporal_benchmark

    root = Path(DATA)
    method = MethodConfig()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if action == "readiness":
        active = snapshots.active_snapshot_id(root)
        manifest = (
            snapshots.read_manifest(snapshots.snapshot_path(root, active)) if active else None
        )
        return {
            "snapshots": snapshots.list_snapshots(root),
            "research_snapshots": snapshots.list_snapshots(root / "research"),
            "active": active,
            "active_counts": manifest.counts if manifest else None,
            "active_encoder": manifest.encoder.model_dump() if manifest else None,
            "models": sorted(p.name for p in (root / "models").glob("*"))
            if (root / "models").exists()
            else [],
        }
    if action == "check-release":
        return asdict(sync.check_release(root))
    if action == "download-models":
        ckpt = download_checkpoint(
            root / "models", method.model.checkpoint, method.model.checkpoint_sha256
        )
        download_model(root / "models" / "prott5")
        volume.commit()
        return {
            "tabicl": ckpt.name,
            "prott5": sorted(p.name for p in (root / "models" / "prott5").iterdir()),
        }
    if action == "build-snapshot":
        sources = _sources(subset)
        compat = _compatibility(sources)
        sid = snapshot_id or f"{subset}-{stamp}"
        kind = "production" if subset == "full" else "real_subset"
        path, plan = sync.apply_update(
            root,
            sources,
            sid,
            method,
            kind=kind,
            compatibility=compat["verdict"] if compat else None,
        )
        snapshots.publish(root, sid)
        volume.commit()
        manifest = snapshots.read_manifest(path)
        return {
            "snapshot": sid,
            "published": True,
            "counts": manifest.counts,
            "coverage": manifest.coverage,
            "compatibility": compat,
            **plan.summary(),
        }
    if action == "build-research":
        if not cutoff:
            raise ValueError("--cutoff YYYY-MM-DD is required for build-research")
        sources = _sources(subset)
        product = snapshots.active_snapshot_id(root)
        compat = (
            snapshots.read_manifest(snapshots.snapshot_path(root, product)).encoder.compatibility
            if product
            else None
        )
        year = cutoff[:4]
        sid = snapshot_id or f"research-{subset}-{year}"
        research_root = root / "research"
        if not snapshots.snapshot_path(research_root, sid).exists():
            sync.apply_update(
                research_root,
                sources,
                sid,
                method,
                kind="research",
                compatibility=compat,
                cutoff=cutoff,
            )
        path = snapshots.snapshot_path(research_root, sid)
        bench = make_temporal_benchmark(
            sources / "annotations.gaf.gz",
            Ontology.from_obo(path / "go-basic.obo"),
            cutoff,
            datetime.now(UTC).strftime("%Y-%m-%d"),
            root / "benchmarks" / f"{subset}-{year}",
        )
        volume.commit()
        return {
            "research_snapshot": sid,
            "counts": snapshots.read_manifest(path).counts,
            "targets": len(bench.targets),
            "future_annotations": sum(len(v) for v in bench.ground_truth.values()),
        }
    if action == "publish":
        snapshots.publish(root, snapshot_id)
        volume.commit()
        return {"active": snapshot_id}
    if action == "rollback":
        active = snapshots.rollback(root)
        volume.commit()
        return {"active": active}
    raise ValueError(f"Unknown action {action!r}")


@app.function(
    image=ops_image,
    volumes={DATA: volume.read_only()},
    cpu=2.0,
    memory=8192,
    timeout=900,
    retries=0,
)
def smoke(accession: str = "") -> dict:
    """Full product path (live UniProt/QuickGO → GPU worker) on the active snapshot."""
    from protloom.config import MethodConfig, RuntimeSettings
    from protloom.providers.quickgo import QuickGOClient
    from protloom.providers.uniprot import UniProtClient
    from protloom.schemas import ProteinQuery
    from protloom.service import ProtLoomService, SnapshotRegistry

    settings = RuntimeSettings.from_env().model_copy(update={"prediction_enabled": True})
    registry = SnapshotRegistry(Path(DATA))
    if not accession:
        snapshot = registry.get(registry.active_id() or "")
        rows = snapshot.labels.direct.getnnz(axis=1)
        row = int(rows.argmax())
        accession = snapshot.store.proteins_by_rows([row])[row].accession
    service = ProtLoomService(
        settings,
        MethodConfig(),
        registry,
        _remote_backend(),
        uniprot=UniProtClient(),
        quickgo=QuickGOClient(),
    )
    result = service.predict(ProteinQuery(accession=accession, limit=10))
    return json.loads(result.model_dump_json())


@app.function(
    image=ops_image,
    gpu=PILOT_GPU,
    volumes={DATA: volume},
    cpu=4.0,
    memory=32768,
    max_containers=1,
    timeout=PILOT_TIMEOUT_S,
    retries=0,
)
def pilot(config_name: str = "pilot-yeast-modal.toml") -> dict:
    """Research pilot predictions with the shared engine and real TabICL (GPU).

    Progress is committed to the volume every 10 targets; rerunning resumes."""
    from research.runner import RunConfig, run

    config = RunConfig.load(Path("/root/research/configs") / config_name, base=Path("/root"))
    out = run(config, checkpoint=volume.commit)
    volume.commit()
    manifest = json.loads((out / "run.json").read_text())
    keys = ("status_counts", "method_seconds", "model", "lightgbm_training", "targets")
    return {k: manifest[k] for k in keys}


@app.function(
    image=ops_image,
    volumes={DATA: volume},
    cpu=4.0,
    memory=16384,
    max_containers=1,
    timeout=3 * 3600,
    retries=0,
)
def evaluate(config_name: str = "pilot-yeast-modal.toml") -> dict:
    """Official CAFA-PK evaluation, diagnostics and bootstrap of a finished pilot (CPU)."""
    from research.evaluation import evaluate_run
    from research.runner import RunConfig

    config = RunConfig.load(Path("/root/research/configs") / config_name, base=Path("/root"))
    report = evaluate_run(config.output, config)
    volume.commit()
    return report


COSTLY = {"download-models", "build-snapshot", "build-research", "smoke", "pilot", "evaluate"}


@app.local_entrypoint()
def main(
    action: str = "readiness",
    subset: str = "yeast",
    snapshot_id: str = "",
    cutoff: str = "",
    accession: str = "",
    confirm_budget: bool = False,
    out: str = "",
) -> None:
    if action in COSTLY and not confirm_budget:
        raise SystemExit(
            f"'{action}' consumes metered compute/storage. Check usable credit and workspace "
            "limits in the Modal dashboard, then rerun with --confirm-budget."
        )
    if action == "publish" and not snapshot_id:
        raise SystemExit("--snapshot-id is required for publish")
    if action == "smoke":
        result = smoke.remote(accession)
    elif action == "pilot":
        result = pilot.remote()
    elif action == "evaluate":
        result = evaluate.remote()
    else:
        result = operate.remote(action, subset, snapshot_id, cutoff)
    text = json.dumps(result, indent=2, default=str)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
