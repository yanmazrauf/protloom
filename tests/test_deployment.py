"""Static checks of the Modal definition (no network, no deployment)."""

import importlib.util
from pathlib import Path

import pytest

from protloom.config import Environment, RuntimeSettings
from protloom.mcp.server import create_app

pytest.importorskip("modal")
MODULE = Path(__file__).resolve().parents[1] / "deployment" / "modal_app.py"


@pytest.fixture(scope="module")
def modal_app():
    spec = importlib.util.spec_from_file_location("modal_app", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_costly_actions_require_explicit_budget_confirmation(modal_app):
    assert {
        "download-models",
        "build-snapshot",
        "build-research",
        "build-structures",
        "smoke",
        "pilot",
        "evaluate",
    } == modal_app.COSTLY
    with pytest.raises(SystemExit, match="confirm-budget"):
        modal_app.main.info.raw_f(action="build-snapshot")


def test_names_and_scale_to_zero(modal_app):
    assert modal_app.app.name == "protloom"
    assert modal_app.VOLUME_NAME == "protloom-data"
    source = MODULE.read_text()
    assert "min_containers=0" in source and "max_containers=1" in source
    assert "schedule=" not in source  # no automatic scheduled sync before approval


def test_production_refuses_unauthenticated_serving(tmp_path):
    with pytest.raises(RuntimeError, match="ACCESS_TOKEN"):
        create_app(RuntimeSettings(environment=Environment.PRODUCTION, reference_root=tmp_path))
