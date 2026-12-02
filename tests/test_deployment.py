"""Static checks of the Modal definition (no network, no deployment)."""

import importlib.util
import re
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


def test_cloud_script_stage_lists_cover_every_gate():
    """Every stage the script gates on must be declared, and classified exactly once."""
    source = (MODULE.parent / "cloud.ps1").read_text()

    def listed(name: str) -> set[str]:
        match = re.search(rf"\${name}\s*=\s*@\((.*?)\)", source, re.DOTALL)
        assert match, name
        return set(re.findall(r'"([a-z-]+)"', match.group(1)))

    local, metered, optional = (
        listed("LocalStages"),
        listed("MeteredStages"),
        listed("OptionalStages"),
    )
    gated = set(re.findall(r'Should-Run "([a-z-]+)"', source))
    assert gated == local | metered, gated.symmetric_difference(local | metered)
    assert not (local & metered)  # a stage is local or metered, never both
    assert optional <= metered  # opt-in stages all reach Modal
    # Local-only runs must not be refused for budget reasons.
    assert "$metered -and -not $ConfirmBudget" in source
