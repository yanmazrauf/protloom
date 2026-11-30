"""Modal deployment: CPU MCP endpoint, on-demand inference worker and gated operations.

Nothing here runs automatically. Every command is started manually by the owner:

    uv run modal volume create protloom-data                      # once
    uv run modal secret create protloom-runtime PROTLOOM_ACCESS_TOKEN=<random 32+ chars> \
        PROTLOOM_PREDICTION_ENABLED=0
    uv run modal run deployment/modal_app.py --action readiness   # cheap: lists the volume
    uv run modal deploy deployment/modal_app.py                   # private endpoint

Costly actions (model download, snapshot builds, research runs) refuse to start unless
``--confirm-budget`` is passed after the owner has checked the usable credit and the
workspace limits in the Modal dashboard. A local flag is not a billing cap.
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "protloom"
VOLUME_NAME = "protloom-data"
SECRET_NAME = "protloom-runtime"  # noqa: S105 - name of a Modal secret, not a value
DATA = "/data"
REPO = Path(__file__).resolve().parents[1]
UI_HTML = REPO / "src" / "protloom" / "mcp" / "static" / "analysis.html"

# Profiled values must replace these candidates before public use (spec §7.1).
WORKER_GPU = os.environ.get("PROTLOOM_WORKER_GPU", "L4") or None
WORKER_CPU, WORKER_MEMORY_MB, WORKER_TIMEOUT_S = 4.0, 16384, 300

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)
runtime = modal.Secret.from_name(SECRET_NAME)

_base = modal.Image.debian_slim(python_version="3.12").env(
    {
        "PROTLOOM_ENV": "production",
        "PROTLOOM_REFERENCE_ROOT": DATA,
        "PROTLOOM_MODEL_DIR": f"{DATA}/models",
        "HF_HUB_OFFLINE": "1",
    }
)
endpoint_image = (
    _base.uv_sync(str(REPO), frozen=True)
    .add_local_python_source("protloom")
    .add_local_file(UI_HTML, "/root/protloom/mcp/static/analysis.html")
)
worker_image = _base.uv_sync(str(REPO), frozen=True, extras=["model"]).add_local_python_source(
    "protloom"
)
ops_image = (
    _base.uv_sync(str(REPO), frozen=True, extras=["model"])
    .env({"HF_HUB_OFFLINE": "0"})
    .add_local_python_source("protloom")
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
    from protloom.service import PredictionRequest, PredictionResponse

    def backend(request: PredictionRequest) -> PredictionResponse:
        return PredictionResponse.model_validate(
            Worker().predict.remote(request.model_dump(mode="json"))
        )

    return create_app(backend=backend)


@app.function(
    image=ops_image,
    volumes={DATA: volume},
    cpu=4.0,
    memory=32768,
    max_containers=1,
    timeout=6 * 3600,
    retries=0,
)
def operate(action: str, subset: str = "yeast", snapshot_id: str = "") -> dict:
    """Single-writer maintenance on the data volume. Commits only complete artifacts."""
    from protloom.config import MethodConfig
    from protloom.data import preparation, snapshots, sync
    from protloom.engine.predictor import download_checkpoint
    from protloom.providers.prott5 import download_model

    root = Path(DATA)
    method = MethodConfig()
    if action == "readiness":
        return {
            "snapshots": snapshots.list_snapshots(root),
            "active": snapshots.active_snapshot_id(root),
            "models": sorted(p.name for p in (root / "models").glob("*"))
            if (root / "models").exists()
            else [],
        }
    if action == "check-release":
        from dataclasses import asdict

        return asdict(sync.check_release(root))
    if action == "download-models":
        ckpt = download_checkpoint(
            root / "models", method.model.checkpoint, method.model.checkpoint_sha256
        )
        download_model(root / "models" / "prott5")
        volume.commit()
        return {"tabicl": ckpt.name, "prott5": "models/prott5"}
    if action == "build-snapshot":
        sources = root / "sources" / subset
        preparation.download_sources(sources, subset)
        sid = snapshot_id or f"{subset}-{os.environ.get('MODAL_TASK_ID', 'build')[:12]}"
        path, plan = sync.apply_update(
            root,
            sources,
            sid,
            method,
            do_publish=False,
            kind="production" if subset == "full" else "real_subset",
        )
        volume.commit()
        return {"snapshot": path.name, **plan.summary()}
    if action == "publish":
        snapshots.publish(root, snapshot_id)
        volume.commit()
        return {"active": snapshot_id}
    if action == "rollback":
        active = snapshots.rollback(root)
        volume.commit()
        return {"active": active}
    raise ValueError(f"Unknown action {action!r}")


COSTLY = {"download-models", "build-snapshot"}


@app.local_entrypoint()
def main(
    action: str = "readiness",
    subset: str = "yeast",
    snapshot_id: str = "",
    confirm_budget: bool = False,
) -> None:
    if action in COSTLY and not confirm_budget:
        raise SystemExit(
            f"'{action}' consumes metered compute/storage (up to 6 h on 4 vCPU / 32 GiB). "
            "Check usable credit and workspace limits in the Modal dashboard, then rerun "
            "with --confirm-budget."
        )
    if action == "publish" and not snapshot_id:
        raise SystemExit("--snapshot-id is required for publish")
    print(operate.remote(action, subset, snapshot_id))
