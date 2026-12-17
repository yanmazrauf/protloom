"""Real-model checks. Run with the `model` extra and PROTLOOM_MODEL_DIR containing the
pinned TabICL checkpoint (and `prott5/` for the encoder test)."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from protloom.config import MethodConfig
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.ontology import Aspect
from protloom.schemas import AspectOutcome
from tests.conftest import reference_query

METHOD = MethodConfig()
MODEL_DIR = Path(os.environ.get("PROTLOOM_MODEL_DIR", "models"))
CHECKPOINT = MODEL_DIR / METHOD.model.checkpoint

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(
        not CHECKPOINT.is_file(), reason=f"TabICL checkpoint not present at {CHECKPOINT}"
    ),
]


def _state_digest(state_dict) -> str:
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        digest.update(key.encode())
        digest.update(state_dict[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def test_tabicl_conditions_without_updating_weights():
    torch = pytest.importorskip("torch")
    from tabicl import TabICLClassifier

    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    before = _state_digest(checkpoint["state_dict"])
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 8))
    y = (x[:, 0] > 0).astype(int)
    clf = TabICLClassifier(
        n_estimators=2,
        model_path=CHECKPOINT,
        allow_auto_download=False,
        device="cpu",
        random_state=0,
    )
    clf.fit(x, y)
    proba = clf.predict_proba(rng.normal(size=(5, 8)))
    assert _state_digest(clf.model_.state_dict()) == before
    assert proba.shape == (5, 2) and np.allclose(proba.sum(axis=1), 1.0)


def test_engine_with_real_tabicl_on_fixture(snapshot, monkeypatch):
    from tabicl import TabICLClassifier

    from protloom.engine.predictor import TabICLScorer

    load_model = TabICLClassifier._load_model
    loads = []

    def load_once(classifier):
        loads.append(True)
        load_model(classifier)

    monkeypatch.setattr(TabICLClassifier, "_load_model", load_once)
    scorer = TabICLScorer(
        CHECKPOINT, n_estimators=2, device="cpu", expected_sha256=METHOD.model.checkpoint_sha256
    )
    vector, sequence, accession = reference_query(snapshot, 30)
    engine = Engine(snapshot, METHOD, scorer)
    query = EngineQuery(vector=vector, sequence=sequence, accession=accession, aspects=[Aspect.MF])
    result = engine.predict(query)
    aspect = result.aspects[0]
    assert aspect.outcome == AspectOutcome.PREDICTED
    assert all(0.0 <= p.score <= 1.0 for p in aspect.predictions)
    assert engine.predict(query).aspects[0].predictions == aspect.predictions
    assert len(loads) == 1
