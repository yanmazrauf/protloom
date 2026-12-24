import csv
import json
from collections import Counter

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from benchmarks.cafa5.encoders import votes
from benchmarks.cafa5.report import stratified_draws
from protloom.config import MethodConfig
from protloom.ontology import Aspect
from research.cafa5 import EXCLUDED, PER_TAXON, SIZE, TAXA, config

HERE = EXCLUDED.parent


def test_holdout_excludes_prior_targets_and_uses_production_settings():
    excluded = set(EXCLUDED.read_text().split())
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert manifest["method_fingerprint"] == "919ab79619d1e3d8"
    assert manifest["estimators"] == 8
    with (HERE / "targets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for aspect in Aspect:
        assert MethodConfig.model_validate(config(aspect).method) == MethodConfig()
        group = [row for row in rows if row["aspect"] == aspect.value]
        ids = {row["accession"] for row in group}
        assert len(ids) == SIZE and not ids.intersection(excluded)
        counts = Counter(r["organism"] for r in group if r["method"] == "protloom")
        assert counts == {name: PER_TAXON for name in TAXA.values()}
        for method in {row["method"] for row in group}:
            labels = [row["accession"] for row in group if row["method"] == method]
            assert set(labels) == ids and len(labels) == SIZE


def test_readme_reports_the_published_scores():
    readme = (HERE / "README.md").read_text(encoding="utf-8")
    with (HERE / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for method in {row["method"] for row in rows}:
        group = [r for r in rows if r["method"] == method]
        assert [r["aspect"] for r in group] == [a.value for a in Aspect]
        cells = [f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" for r in group]
        assert " | ".join(cells) in readme


def test_stratified_resampling_preserves_species_counts():
    taxa = np.tile(list(TAXA), PER_TAXON)
    weights = stratified_draws(taxa, 100)
    assert np.array_equal(weights, stratified_draws(taxa, 100))
    for taxon in TAXA:
        assert np.all(weights[:, taxa == taxon].sum(axis=1) == PER_TAXON)
    with pytest.raises(ValueError, match="sample size"):
        stratified_draws(taxa[:-1], 10)


def test_encoder_votes_exclude_self_and_ignore_negative_similarity():
    vectors = np.array([[1, 0], [1, 1], [-1, 0]])
    labels = csr_matrix(np.eye(3))
    expected = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
    np.testing.assert_allclose(votes(vectors, labels, k=2), expected)


def test_species_results_match_target_rows():
    with (HERE / "targets.csv").open() as handle:
        targets = list(csv.DictReader(handle))
    with (HERE / "species.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(Aspect) * len(TAXA) * 7
    for row in rows:
        group = [
            t for t in targets if all(t[k] == row[k] for k in ("aspect", "organism", "method"))
        ]
        assert len(group) == int(row["targets"]) == PER_TAXON
        assert sum(int(t["positives"]) for t in group) == int(row["positives"])
        assert np.mean([float(t["average_precision"]) for t in group]) == pytest.approx(
            float(row["map"]), abs=5.1e-6
        )
