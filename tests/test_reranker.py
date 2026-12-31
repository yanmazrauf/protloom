"""Exercise the production score and model binding without a GPU or PyTorch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from protloom.data.snapshots import SnapshotRegistry, sha256_file
from protloom.inference import KnownTermIn, PredictionRequest, run_prediction
from protloom.mlp import (
    FOLDS,
    MLP_WEIGHT,
    MODEL_NAME,
    Reranker,
    model_key,
    model_path,
    route,
    sequence_fold,
)
from protloom.ontology import Aspect
from protloom.schemas import Status
from protloom.training import training_splits
from tests.conftest import reference_query


@pytest.fixture
def model_dir():
    # The snapshot digest can exceed MAX_PATH under the Windows system temp path.
    with TemporaryDirectory(dir=Path.cwd()) as root:
        yield Path(root)


@pytest.fixture
def bundle(snapshot, model_dir):
    folder = model_path(model_dir, snapshot)
    folder.mkdir(parents=True)
    vector, sequence, accession = reference_query(snapshot, 0)
    rows = np.asarray(snapshot.rows_with_sequence(snapshot.row_sequence_hash[0]))
    assert {0, 1}.issubset(rows)
    models = {}
    for aspect in Aspect:
        key = route(snapshot, aspect, rows)
        assert key == model_key(aspect, sequence_fold(snapshot.row_sequence_hash[0]))
        assert route(snapshot, aspect, rows[:0]) == model_key(aspect, None)
        terms = snapshot.term_ids[snapshot.term_aspect == aspect]
        path = folder / f"{key}.npz"
        np.savez(
            path,
            mean=np.zeros_like(vector),
            sd=np.ones_like(vector),
            terms=terms,
            **{
                "0.weight": np.zeros((2, vector.size)),
                "0.bias": np.zeros(2),
                "1.weight": np.ones(2),
                "1.bias": np.zeros(2),
                "4.weight": np.zeros((len(terms), 2)),
                "4.bias": np.linspace(-4, 4, len(terms)),
            },
        )
        for fold in (None, *range(FOLDS)):
            models[model_key(aspect, fold)] = dict(sha256=sha256_file(path), outputs=len(terms))
    info = dict(
        snapshot=snapshot.id,
        manifest_sha256=folder.name,
        folds=FOLDS,
        encoder=snapshot.manifest.encoder.fingerprint,
        models=models,
    )
    (folder / "manifest.json").write_text(json.dumps(info))
    return PredictionRequest(
        request_id="check",
        snapshot_id=snapshot.id,
        sequence=sequence,
        accession=accession,
        aspects=list(Aspect),
        limit=100,
    )


def test_supported_reranking_before_limit(bundle, reference_root, snapshot, method, model_dir):
    registry = SnapshotRegistry(reference_root)
    baseline = run_prediction(bundle, registry, method)
    result = run_prediction(bundle, registry, method, model_dir=model_dir)
    assert result.status == Status.OK
    assert result.versions.model == MODEL_NAME
    assert result.versions.model_bundle == sha256_file(
        model_path(model_dir, snapshot) / "manifest.json"
    )
    short = run_prediction(
        bundle.model_copy(update={"limit": 1}), registry, method, model_dir=model_dir
    )
    assert len(result.aspects) == 3
    for original, group, top in zip(baseline.aspects, result.aspects, short.aspects, strict=True):
        votes = {p.go_id: p.score for p in original.predictions}
        assert votes and votes == {p.go_id: p.transfer_score for p in group.predictions}
        assert top.predictions == group.predictions[:1]
        for p in group.predictions:
            assert p.score == pytest.approx(0.25 * p.transfer_score + 0.75 * p.mlp_score, abs=1e-6)
            assert p.evidence.neighbors


def test_hierarchy(snapshot, model_dir, bundle):
    model = Reranker(snapshot, model_dir)
    vector, *_ = reference_query(snapshot, 0)
    scores = model.score(Aspect.MF, vector, np.array([0, 1]))
    assert any(scores.propagated[t] > v for t, v in scores.raw.items())
    for child, score in scores.raw.items():
        for parent in snapshot.ontology.ancestors(child) & scores.raw.keys():
            assert scores.propagated[parent] >= score


@pytest.mark.parametrize("failure", ["snapshot", "encoder", "weights", "missing"])
def test_invalid_bundle_fails_closed(bundle, reference_root, snapshot, method, model_dir, failure):
    folder = model_path(model_dir, snapshot)
    path = folder / "manifest.json"
    info = json.loads(path.read_text())
    if failure == "weights":
        next(folder.glob("MF-*.npz")).write_bytes(b"corrupt")
    elif failure == "missing":
        path.unlink()
    else:
        info[failure] = "different"
        path.write_text(json.dumps(info))
    result = run_prediction(bundle, SnapshotRegistry(reference_root), method, model_dir=model_dir)
    assert result.status == Status.NOT_READY
    assert not result.aspects


def test_serving_route_excludes_every_training_copy(snapshot):
    splits = {key: set(rows) for key, _, rows in training_splits(snapshot)}
    assert len(splits) == len(Aspect) * (FOLDS + 1)
    for aspect in Aspect:
        full = splits[model_key(aspect, None)]
        assert full == set(np.flatnonzero(snapshot.aspect_annotated[aspect]))
        for row in full:
            matches = np.asarray(snapshot.rows_with_sequence(snapshot.row_sequence_hash[row]))
            selected = route(snapshot, aspect, matches)
            assert splits[selected].isdisjoint(matches)
            assert sum(row in splits[model_key(aspect, i)] for i in range(FOLDS)) == FOLDS - 1


def test_production_weight_and_fold_counts():
    assert MLP_WEIGHT == 0.75
    models = json.loads(Path("deployment/model-manifest.json").read_text())["models"]
    for aspect in Aspect:
        head = models[model_key(aspect, None)]
        held_out = [models[model_key(aspect, i)] for i in range(FOLDS)]
        assert sum(h["rows"] for h in held_out) == (FOLDS - 1) * head["rows"]
        assert all(h["outputs"] <= head["outputs"] for h in held_out)
    assert all(h["max_error"] < 1e-5 for h in models.values())


def test_only_visible_aspect_skips_network(bundle, reference_root, snapshot, method, model_dir):
    term = next(
        str(snapshot.term_ids[i])
        for i in snapshot.labels.direct[0].indices
        if snapshot.term_aspect[i] == Aspect.MF
    )
    request = bundle.model_copy(update={"known": [KnownTermIn(go_id=term, reliability=1.0)]})
    for path in model_path(model_dir, snapshot).glob("MF-*.npz"):
        path.unlink()
    result = run_prediction(request, SnapshotRegistry(reference_root), method, model_dir=model_dir)
    assert result.status == Status.OK and len(result.aspects) == 3
    for group in result.aspects:
        assert group.predictions
        if group.aspect == Aspect.MF:
            assert group.mlp_head is None
            for prediction in group.predictions:
                assert prediction.mlp_score is None
                assert prediction.transfer_score == prediction.score
                assert prediction.go_id != term
        else:
            assert group.mlp_head and any(p.mlp_score is not None for p in group.predictions)
