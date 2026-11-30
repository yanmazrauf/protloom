"""The UI's committed demo fixtures must validate against the Python contracts, and the
UI validates the same files with zod (ui/tests/view.test.tsx)."""

import json
from pathlib import Path

from protloom.schemas import SCHEMA_VERSION, AnalysisResult, ComparisonResult

FIXTURES = Path(__file__).resolve().parents[1] / "ui" / "tests" / "fixtures"


def _load(name):
    payload = json.loads((FIXTURES / name).read_text())
    assert payload.pop("schema_version") == SCHEMA_VERSION
    return payload.pop("kind"), payload


def test_analysis_fixture_matches_contract():
    kind, payload = _load("analysis.demo.json")
    result = AnalysisResult.model_validate(payload)
    assert kind == "AnalysisResult"
    assert result.versions.snapshot_kind == "synthetic_fixture"  # visibly demo data


def test_comparison_fixture_matches_contract():
    kind, payload = _load("comparison.demo.json")
    result = ComparisonResult.model_validate(payload)
    assert kind == "ComparisonResult" and result.comparable
