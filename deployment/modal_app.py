"""Modal serving app: CPU MCP endpoint and an on-demand inference worker."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import modal

APP_NAME = "protloom"
VOLUME_NAME = "protloom-data"
SECRET_NAME = "protloom-runtime"  # noqa: S105 - name of a Modal secret, not a value
PUBLIC_PREDICTIONS_PER_DAY = 12
DATA = "/data"
REPO = Path(__file__).resolve().parents[1]
UI_HTML = REPO / "src" / "protloom" / "mcp" / "static" / "analysis.html"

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
# --no-default-groups: the images contain runtime dependencies only (no dev/research tools).
endpoint_image = _base.uv_sync(str(REPO), frozen=True, extra_options="--no-default-groups")
if os.environ.get("PROTLOOM_MODAL_PUBLIC_RELEASE") == "1":
    endpoint_image = endpoint_image.env({"PROTLOOM_MODAL_PUBLIC_RELEASE": "1"})
endpoint_image = endpoint_image.add_local_python_source("protloom").add_local_file(
    UI_HTML, "/root/protloom/mcp/static/analysis.html"
)
endpoint_image = endpoint_image.add_local_dir(
    REPO / "src" / "protloom" / "mcp" / "public", "/root/protloom/mcp/public"
)
worker_image = _base.uv_sync(
    str(REPO), frozen=True, extras=["model"], extra_options="--no-default-groups"
).add_local_python_source("protloom")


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
        from protloom.data.snapshots import SnapshotRegistry
        from protloom.inference import model_backend

        root = Path(DATA)
        self.backend = model_backend(SnapshotRegistry(root), MethodConfig(), root / "models")

    @modal.method()
    def predict(self, payload: dict) -> dict:
        from protloom.data.snapshots import snapshot_path
        from protloom.inference import PredictionRequest

        request = PredictionRequest.model_validate(payload)
        if not snapshot_path(Path(DATA), request.snapshot_id).exists():
            volume.reload()
        return self.backend(request).model_dump(mode="json")


def _remote_backend():
    from protloom.inference import PredictionRequest, PredictionResponse

    def backend(request: PredictionRequest) -> PredictionResponse:
        return PredictionResponse.model_validate(
            Worker().predict.remote(request.model_dump(mode="json"))
        )

    return backend


def _reserve_public_prediction(quota: modal.Dict) -> bool:
    day = datetime.now(UTC).date().isoformat()
    return any(
        quota.put(f"{day}/{slot}", True, skip_if_exists=True)
        for slot in range(PUBLIC_PREDICTIONS_PER_DAY)
    )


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
    """MCP endpoint with an explicit public-release gate and shared daily quota."""
    from protloom.config import RuntimeSettings
    from protloom.mcp.server import create_app

    settings = RuntimeSettings.from_env()
    public = os.environ.get("PROTLOOM_MODAL_PUBLIC_RELEASE") == "1"
    settings = settings.model_copy(update={"public_serving": public})
    if not public:
        return create_app(settings, backend=_remote_backend())
    quota = modal.Dict.from_name("protloom-public-quota", create_if_missing=True)
    return create_app(
        settings,
        backend=_remote_backend(),
        reserve_prediction=lambda: _reserve_public_prediction(quota),
    )
