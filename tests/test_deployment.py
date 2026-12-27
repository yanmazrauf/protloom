"""Static checks of the Modal definition (no network, no deployment)."""

import importlib.util
import re
from pathlib import Path

import pytest

from protloom.config import Environment, RuntimeSettings
from protloom.mcp.server import create_app

pytest.importorskip("modal")
MODULE = Path(__file__).resolve().parents[1] / "deployment" / "modal_app.py"
OPERATIONS = MODULE.with_name("modal_operations.py")


def load_modal_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_costly_actions_require_explicit_budget_confirmation():
    modal_operations = load_modal_module(OPERATIONS)
    assert {
        "train-mlp",
        "download-models",
        "build-snapshot",
        "build-research",
        "build-structures",
        "smoke",
        "pilot",
        "evaluate",
    } == modal_operations.COSTLY
    with pytest.raises(SystemExit, match="confirm-budget"):
        modal_operations.main.info.raw_f(action="build-snapshot")


def test_build_snapshot_only_stages(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from protloom.data import snapshots, sync

    operations = load_modal_module(OPERATIONS)
    published = []
    commits = []
    monkeypatch.setattr(operations, "DATA", str(tmp_path))
    monkeypatch.setattr(operations, "_sources", lambda *_: tmp_path)
    monkeypatch.setattr(operations, "_compatibility", lambda _: None)
    monkeypatch.setattr(operations, "volume", SimpleNamespace(commit=lambda: commits.append(True)))
    monkeypatch.setattr(snapshots, "publish", lambda _, sid: published.append(sid))
    monkeypatch.setattr(
        snapshots, "read_manifest", lambda _: SimpleNamespace(counts={}, coverage={})
    )
    monkeypatch.setattr(
        sync, "apply_update", lambda *_, **__: (tmp_path, SimpleNamespace(summary=dict))
    )
    operate = operations.operate.local
    assert operate("build-snapshot", snapshot_id="candidate")["published"] is False
    assert published == [] and len(commits) == 1
    from protloom import mlp

    monkeypatch.setattr(
        snapshots,
        "Snapshot",
        lambda *a, **kw: SimpleNamespace(close=lambda: None, id="candidate", path=tmp_path),
    )
    with pytest.raises(FileNotFoundError):
        operate("publish", snapshot_id="candidate")
    assert not published
    monkeypatch.setattr(mlp, "Reranker", lambda *_: SimpleNamespace(models={}))
    assert operate("publish", snapshot_id="candidate") == {"active": "candidate"}
    assert published == ["candidate"] and len(commits) == 2


def test_names_and_scale_to_zero():
    modal_app = load_modal_module(MODULE)
    assert modal_app.app.name == "protloom"
    assert modal_app.VOLUME_NAME == "protloom-data"
    source = MODULE.read_text()
    assert "min_containers=0" in source and "max_containers=1" in source
    assert "schedule=" not in source  # no automatic scheduled sync before approval
    assert "modal_operations" not in source and "@app.local_entrypoint" not in source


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

    local, metered, defaults = (
        listed("LocalStages"),
        listed("MeteredStages"),
        listed("Only"),
    )
    gated = set(re.findall(r'\$selected -contains "([a-z-]+)"', source))
    assert gated == local | metered, gated.symmetric_difference(local | metered)
    assert not (local & metered)  # a stage is local or metered, never both
    assert defaults == {"test", "setup", "data"}
    # Local-only runs must not be refused for budget reasons.
    assert "$metered -and -not $ConfirmBudget" in source
