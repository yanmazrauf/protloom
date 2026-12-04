"""FastMCP server (Streamable HTTP at ``/mcp``) with the embedded analysis UI resource.

Local development::

    uv run python -m protloom.data.preparation fixture --root data/reference --publish
    PROTLOOM_REFERENCE_ROOT=data/reference uv run python -m protloom.mcp.server

Prediction stays disabled unless ``PROTLOOM_PREDICTION_ENABLED=1`` and the TabICL
checkpoint is available under ``PROTLOOM_MODEL_DIR``.
"""

from __future__ import annotations

import argparse
import hmac
import logging
from collections.abc import Callable
from pathlib import Path

from fastmcp import FastMCP
from fastmcp.server.auth import AccessToken, TokenVerifier
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from protloom.config import Environment, MethodConfig, RuntimeSettings
from protloom.mcp.tools import UI_URI, register_tools
from protloom.providers.quickgo import QuickGOClient
from protloom.providers.uniprot import UniProtClient
from protloom.service import PredictionBackend, ProtLoomService, SnapshotRegistry, run_prediction

log = logging.getLogger(__name__)

UI_HTML = Path(__file__).parent / "static" / "analysis.html"
PUBLIC_DOCS = Path(__file__).parent / "public"

INSTRUCTIONS = (
    "ProtLoom ranks plausible additional Gene Ontology functions for a protein using a frozen "
    "tabular foundation model conditioned on reference proteins selected for the protein's "
    "visible knowledge. Known database annotations are shown separately from predictions. "
    "Lead with the answer to the user's question in everyday language. Explain whether the "
    "prediction describes molecular activity, a biological process, or cellular location. "
    "Use term names first and keep identifiers and scores for details. Attribute any "
    "outside biological context separately and explain model support only from the tool evidence. "
    "A prediction response already includes the protein's known database annotations and their "
    "evidence. Use one predict_functions call when the user asks for both; use analyze_protein "
    "for a standalone request for known annotations. "
    "Scores are research rankings, not probabilities or experimental evidence. Resolve "
    "ambiguous names with search_proteins first; run compare_predictions only on request."
)


class SharedTokenVerifier(TokenVerifier):
    """Bearer-token access control for private testing (constant-time comparison)."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self._token = token

    async def verify_token(self, token: str) -> AccessToken | None:
        if hmac.compare_digest(token.encode(), self._token.encode()):
            return AccessToken(token="<redacted>", client_id="protloom-private", scopes=[])  # noqa: S106
        return None


def load_ui_html() -> str:
    if UI_HTML.is_file():
        return UI_HTML.read_text(encoding="utf-8")
    return (
        "<!doctype html><html><body><p>ProtLoom UI bundle is not built. "
        "Run <code>npm --prefix ui run build</code>.</p></body></html>"
    )


def create_server(service: ProtLoomService, settings: RuntimeSettings) -> FastMCP:
    auth = (
        SharedTokenVerifier(settings.access_token)
        if settings.access_token and not settings.public_serving
        else None
    )
    mcp = FastMCP("ProtLoom", instructions=INSTRUCTIONS, version="0.1.0", auth=auth)
    register_tools(mcp, service)

    @mcp.resource(
        UI_URI,
        name="ProtLoom analysis view",
        description="Interactive view of known annotations and predicted GO functions",
    )
    def analysis_view() -> str:
        return load_ui_html()

    @mcp.custom_route("/healthz", methods=["GET"])
    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/readyz", methods=["GET"])
    async def readyz(_: Request) -> JSONResponse:
        state = service.readiness()
        return JSONResponse(state, status_code=200 if state["snapshot_ready"] else 503)

    if settings.public_serving:

        @mcp.custom_route("/guide", methods=["GET"])
        async def guide(_: Request) -> FileResponse:
            return FileResponse(PUBLIC_DOCS / "guide.html")

        @mcp.custom_route("/privacy", methods=["GET"])
        async def privacy(_: Request) -> FileResponse:
            return FileResponse(PUBLIC_DOCS / "privacy.html")

        @mcp.custom_route("/icon.png", methods=["GET"])
        async def icon(_: Request) -> FileResponse:
            return FileResponse(PUBLIC_DOCS / "icon.png")

    return mcp


def local_backend(
    settings: RuntimeSettings, method: MethodConfig, registry: SnapshotRegistry
) -> PredictionBackend | None:
    """In-process backend using the real TabICL checkpoint (no fallback model)."""
    if settings.model_dir is None:
        return None
    from protloom.engine.predictor import TabICLScorer

    def scorer():
        return TabICLScorer(
            settings.model_dir / method.model.checkpoint,
            n_estimators=method.model.n_estimators,
            batch_size=method.model.batch_size,
            seed=method.seed,
            expected_sha256=method.model.checkpoint_sha256,
        )

    def encoder():
        from protloom.providers.prott5 import ProtT5Encoder

        return ProtT5Encoder(settings.model_dir / "prott5")

    return lambda request: run_prediction(request, registry, method, scorer, encoder)


def build_service(
    settings: RuntimeSettings,
    backend: PredictionBackend | None = None,
    reserve_prediction: Callable[[], bool] | None = None,
) -> ProtLoomService:
    method = settings.load_method_config()
    registry = SnapshotRegistry(settings.reference_root) if settings.reference_root else None
    if backend is None and registry is not None:
        backend = local_backend(settings, method, registry)
    return ProtLoomService(
        settings,
        method,
        registry,
        backend,
        uniprot=UniProtClient() if settings.live_providers else None,
        quickgo=QuickGOClient() if settings.live_providers else None,
        reserve_prediction=reserve_prediction,
    )


def _limit_public_body(app: ASGIApp) -> ASGIApp:
    async def limited(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await app(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > 16 * 1024:
                await JSONResponse({"error": "Request body is too large."}, status_code=413)(
                    scope, receive, send
                )
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        request_message: list[Message] = [{"type": "http.request", "body": bytes(body)}]

        async def replay() -> Message:
            if request_message:
                return request_message.pop()
            return await receive()

        await app(scope, replay, send)

    return limited


def create_app(
    settings: RuntimeSettings | None = None,
    backend: PredictionBackend | None = None,
    reserve_prediction: Callable[[], bool] | None = None,
):
    """ASGI application for uvicorn or Modal."""
    settings = settings or RuntimeSettings.from_env()
    if settings.public_serving:
        if settings.prediction_enabled and reserve_prediction is None:
            raise RuntimeError("Public predictions require a shared quota.")
        settings = settings.model_copy(
            update={"live_providers": False, "generative_enrichment": False}
        )
    if (
        settings.environment == Environment.PRODUCTION
        and not settings.access_token
        and not settings.public_serving
    ):
        raise RuntimeError(
            "Refusing to serve production without PROTLOOM_ACCESS_TOKEN or an "
            "explicitly enabled public-serving gate"
        )
    mcp = create_server(build_service(settings, backend, reserve_prediction), settings)
    app = mcp.http_app(path="/mcp", stateless_http=True)
    return _limit_public_body(app) if settings.public_serving else app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="protloom.mcp.server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
