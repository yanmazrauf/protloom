import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.transfer.cohort import DEST
from protloom.config import WHITENING_RIDGE, MethodConfig
from protloom.data.vectors import VectorIndex, WhitenedIndex, build_index, normalize_vectors
from protloom.engine.ranking import rank_predictions
from protloom.ontology import Aspect
from tests.test_engine import ROW, known_terms, make_state


def test_whitened_neighbors_match_regularized_cosine():
    vectors = normalize_vectors(np.random.default_rng(0).normal(size=(12, 5)), dim=5)
    source = VectorIndex(build_index(vectors), np.arange(len(vectors)))
    rows = np.arange(2, 12)
    index = WhitenedIndex.fit(source, rows)
    result = index.search(vectors[0], 128)
    x = vectors[rows].astype(float)
    q = vectors[0] - x.mean(0)
    x -= x.mean(0)
    metric = np.linalg.inv(x.T @ x / len(x) + np.eye(5) * WHITENING_RIDGE)
    sims = x @ metric @ q / np.sqrt((q @ metric @ q) * np.sum((x @ metric) * x, axis=1))
    order = np.argsort(-sims)
    np.testing.assert_array_equal(result.rows[0], rows[order])
    np.testing.assert_allclose(result.similarities[0], sims[order], atol=1e-5)


def test_cross_aspect_evidence_does_not_dilute_sequence_support(snapshot, method):
    known = known_terms(snapshot, ROW, Aspect.MF)
    assert known
    empty = make_state(snapshot, method)
    partial = make_state(snapshot, method, known=known)
    assert partial.transfer(Aspect.MF)[1]
    for aspect in [Aspect.BP, Aspect.CC]:
        seq, ann, matches = partial.transfer(aspect)
        assert seq and seq == empty.transfer(aspect)[0]
        assert not ann and not len(matches)
        neighbors = partial.transfer_neighbors(aspect)
        assert snapshot.aspect_annotated[aspect][neighbors.rows].all()
        assert not np.intersect1d(neighbors.rows, partial.excluded).size
        key = ("whitened", aspect)
        cached = snapshot.artifact_cache[key]
        assert not np.intersect1d(cached.rows, partial.excluded).size
        same = make_state(snapshot, method)
        same.transfer(aspect)
        assert snapshot.artifact_cache[key] is cached
        positive = neighbors.similarities[0] > 0
        accessions = partial.accessions(neighbors.rows[0][positive])
        sims = dict(zip(accessions, neighbors.similarities[0][positive], strict=True))
        predictions = rank_predictions(partial, aspect, 10)
        assert predictions
        for pred in predictions:
            assert pred.evidence.neighbors and pred.annotation_score is None
            for hit in pred.evidence.neighbors:
                assert hit.source == "sequence"
                assert hit.similarity == pytest.approx(sims[hit.accession], abs=5.1e-5)
        changed = make_state(snapshot, method, row=int(cached.rows[0]))
        changed.transfer(aspect)
        assert snapshot.artifact_cache[key] is not cached
        assert cached.rows[0] not in snapshot.artifact_cache[key].rows


def test_transfer_report_matches_held_out_predictions():
    info = json.loads((DEST / "manifest.json").read_text())
    assert info["method"] == MethodConfig().transfer_fingerprint()
    with (DEST / "targets.csv").open() as handle:
        cases = list(csv.DictReader(handle))
    with (DEST / "scores.csv").open() as handle:
        scores = list(csv.DictReader(handle))
    prior = {r["accession"] for r in cases if r["split"] != "reserve"}
    reserve = {r["accession"] for r in cases if r["split"] == "reserve"}
    assert not prior & reserve and len(reserve) == 394
    assert len(cases) == info["queries"] == len({(r["accession"], r["aspect"]) for r in cases})
    assert all(r["previous"] == r["protloom"] for r in cases if r["category"] == "PK")
    assert len([r for r in scores if r["confidence"] == "0.9875"]) == 4
    readme = Path("README.md").read_text(encoding="utf8")
    for r in scores:
        group = [
            c
            for c in cases
            if c["split"] == r["split"]
            and c["category"] == r["category"]
            and r["aspect"] in (c["aspect"], "mean")
            and not (c["split"] == "reserve" and c["aspect"] == "MF")
        ]
        assert int(r["queries"]) == len(group)
        values = [
            np.mean([float(c[r["method"]]) for c in group if c["aspect"] == a])
            for a in {c["aspect"] for c in group}
        ]
        assert float(r["map"]) == pytest.approx(np.mean(values), abs=1.1e-6)
        if (
            r["aspect"] == "mean"
            and r["split"] != "selection"
            and r["category"] != "PK"
            and r["method"] in ("protloom", "previous", "mlp")
        ):
            assert f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" in readme
