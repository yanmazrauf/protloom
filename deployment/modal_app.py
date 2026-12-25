"""Modal serving app: CPU MCP endpoint and an on-demand inference worker."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import modal
from modal.exception import FunctionTimeoutError

from protloom.config import MethodConfig

APP_NAME = "protloom"
VOLUME_NAME = "protloom-data"
SECRET_NAME = "protloom-runtime"  # noqa: S105 - name of a Modal secret, not a value
PUBLIC_PREDICTIONS_PER_DAY = 12
DATA = "/data"
REPO = Path(__file__).resolve().parents[1]
UI_HTML = REPO / "src" / "protloom" / "mcp" / "static" / "analysis.html"

PUBLIC_RELEASE = os.environ.get("PROTLOOM_MODAL_PUBLIC_RELEASE") == "1"
WORKER_CPU, WORKER_MEMORY_MB, WORKER_TIMEOUT_S = 4.0, 16384, 300
MAX_SERVING_TIMEOUT_S = 140.0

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
if PUBLIC_RELEASE:
    endpoint_image = endpoint_image.env({"PROTLOOM_MODAL_PUBLIC_RELEASE": "1"})
endpoint_image = endpoint_image.add_local_python_source("protloom").add_local_file(
    UI_HTML, "/root/protloom/mcp/static/analysis.html"
)
endpoint_image = endpoint_image.add_local_dir(
    REPO / "src" / "protloom" / "mcp" / "public", "/root/protloom/mcp/public"
)
worker_image = _base.uv_sync(
    str(REPO),
    frozen=True,
    extras=[] if PUBLIC_RELEASE else ["model"],
    extra_options="--no-default-groups",
).add_local_python_source("protloom")


@app.cls(
    image=worker_image,
    gpu=None if PUBLIC_RELEASE else os.environ.get("PROTLOOM_WORKER_GPU") or None,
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
        from protloom.data.snapshots import SnapshotRegistry
        from protloom.inference import model_backend

        root = Path(DATA)
        registry = SnapshotRegistry(root)

        @lru_cache(maxsize=1)
        def backend(method_json: str):
            return model_backend(
                registry, MethodConfig.model_validate_json(method_json), root / "models"
            )

        self.backend = backend

    @modal.method()
    def predict(self, payload: dict, method_json: str) -> dict:
        from protloom.data.snapshots import snapshot_path
        from protloom.inference import PredictionRequest

        request = PredictionRequest.model_validate(payload)
        if not snapshot_path(Path(DATA), request.snapshot_id).exists():
            volume.reload()
        return self.backend(method_json)(request).model_dump(mode="json")


def _remote_backend(method: MethodConfig):
    from protloom.inference import PredictionRequest, PredictionResponse

    method_json = method.model_dump_json()

    def backend(request: PredictionRequest) -> PredictionResponse:
        call = Worker().predict.spawn(request.model_dump(mode="json"), method_json)
        try:
            response = call.get(timeout=request.timeout_s)
        except FunctionTimeoutError as exc:
            raise TimeoutError from exc
        except TimeoutError:
            call.cancel(terminate_containers=True)
            raise
        return PredictionResponse.model_validate(response)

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
    settings = settings.model_copy(
        update={
            "public_serving": public,
            "request_timeout_s": min(settings.request_timeout_s, MAX_SERVING_TIMEOUT_S),
        }
    )
    backend = _remote_backend(settings.load_method_config())
    if not public:
        return create_app(settings, backend=backend)
    quota = modal.Dict.from_name("protloom-public-quota", create_if_missing=True)
    return create_app(
        settings,
        backend=backend,
        reserve_prediction=lambda: _reserve_public_prediction(quota),
    )
