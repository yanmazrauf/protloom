"""Shared fixtures. The synthetic snapshot exercises wiring and leakage rules only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, publish
from protloom.data.synthetic import build_fixture_snapshot


def ridge_scorer(x_context: np.ndarray, y_context: np.ndarray, x_query: np.ndarray) -> np.ndarray:
    """TEST-ONLY stand-in for TabICL: standardized ridge regression squashed to (0, 1).

    Used to test engine wiring deterministically without model weights. Production code
    never uses it; the real adapter is ``TabICLScorer``.
    """
    x = np.nan_to_num(x_context.astype(np.float64))
    q = np.nan_to_num(x_query.astype(np.float64))
    mu, sd = x.mean(axis=0), x.std(axis=0) + 1e-6
    x, q = (x - mu) / sd, (q - mu) / sd
    w = np.linalg.solve(x.T @ x + 10.0 * np.eye(x.shape[1]), x.T @ (2.0 * y_context - 1.0))
    return 1.0 / (1.0 + np.exp(-(q @ w)))


@pytest.fixture(scope="session")
def reference_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("reference")
    path, _ = build_fixture_snapshot(root, "synthetic-fixture", MethodConfig())
    publish(root, path.name)
    return root


@pytest.fixture(scope="session")
def snapshot(reference_root: Path) -> Snapshot:
    snap = Snapshot(reference_root / "snapshots" / "synthetic-fixture", verify=True)
    yield snap
    snap.close()


@pytest.fixture
def method() -> MethodConfig:
    return MethodConfig()


def reference_query(snapshot: Snapshot, row: int):
    """Vector, sequence and accession of a reference protein (for self-exclusion tests)."""
    record = snapshot.store.proteins_by_rows([row])[row]
    vector = snapshot.vectors.vectors(np.asarray([row]))[0]
    return vector, snapshot.store.sequence(record.protein_id), record.accession
