import numpy as np
import pytest

from protloom.config import WHITENING_RIDGE
from protloom.data.vectors import (
    AnnotatedIndex,
    VectorIndex,
    WhitenedIndex,
    build_index,
    normalize_vectors,
)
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


def test_annotated_index_filters_before_top_k():
    vectors = normalize_vectors(np.random.default_rng(4).normal(size=(25, 5)), dim=5)
    source = VectorIndex(build_index(vectors), np.arange(len(vectors)))
    mask = np.arange(len(vectors)) % 2 == 0
    index = AnnotatedIndex.build(source, mask)
    for excluded in ({0, 2, 5}, {6, 8}, set(range(len(mask)))):
        sims = vectors @ vectors[0]
        expected = [i for i in np.argsort(-sims) if mask[i] and i not in excluded][:5]
        result = index.search(vectors[0], 5, excluded)
        np.testing.assert_array_equal(result.rows[0], expected)
        np.testing.assert_allclose(result.similarities[0], sims[expected], atol=1e-6)
    empty = AnnotatedIndex.build(source, np.zeros_like(mask))
    assert empty.search(vectors[0], 5, set()).rows.shape == (1, 0)
