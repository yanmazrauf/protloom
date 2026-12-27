import csv
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.ablation.cohort import DEST as PRIOR
from benchmarks.comparison.external import extract
from benchmarks.comparison.report import DEST, METHODS, normalize


def test_max_propagation_precedes_term_filter_and_known_mask():
    class Graph:
        def ancestors(self, t):
            return range(t)

        def parents(self, t):
            return [t - 1] if t else []

    scores = np.array([[0.1, 0.2, 0.8], [0, 0, 0]])
    filtered = normalize(scores, Graph(), {0: 0, 1: 1, 2: 2}, [[0], []], [0, 1])
    np.testing.assert_array_equal(filtered, [[0, 0.8], [0, 0]])


def test_archive_extract_rejects_unknown_scores_and_keeps_best_duplicate():
    with ZipFile(BytesIO(), "w") as z:
        z.writestr("predictions.tsv", "A\tGO:1\t0.7\nA\tGO:1\t0.2\nB\tGO:2\tnan\n")
        assert extract(z, "esm", {b"A", b"C"}) == {"A": {"GO:1": 0.7}}
        with pytest.raises(ValueError, match="Invalid"):
            extract(z, "esm", {b"B"})


def read(path):
    with path.open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def test_comparison_reuses_only_frozen_test_queries():
    prior = [c for c in read(PRIOR / "targets.csv") if c["split"] == "test"]
    cases = read(DEST / "targets.csv")
    info = json.loads((DEST / "manifest.json").read_text())

    def identity(rows):
        return Counter(
            (c["accession"], c["organism"], c["category"], c["aspect"], c["positives"])
            for c in rows
        )

    assert identity(cases) == identity(prior)
    assert info["method"] == json.loads((PRIOR / "manifest.json").read_text())["transfer"]
    assert len(cases) == info["queries"]
    assert len({c["accession"] for c in cases}) == info["targets"]
    assert sum(int(c["positives"]) for c in cases) == info["positives"]
    assert all(c["protloom"] == c["sequence"] for c in cases if c["category"] == "NK")


def test_comparison_scores_include_unanswered_queries():
    scores = read(DEST / "scores.csv")
    cases = read(DEST / "targets.csv")
    assert {(r["category"], r["aspect"], r["method"]) for r in scores} == {
        (c, a, m) for c in ("NK", "LK", "PK") for a in ("MF", "BP", "CC", "mean") for m in METHODS
    }
    assert sum(bool(r["adjusted_map_low"]) for r in scores) == 11
    assert "benchmarks/comparison" in Path("README.md").read_text(encoding="utf8")
    readme = (DEST / "README.md").read_text(encoding="utf8")
    for r in scores:
        method = r["method"]
        group = [
            c
            for c in cases
            if r["category"] == c["category"] and r["aspect"] in {"mean", c["aspect"]}
        ]
        assert len(group) == int(r["queries"]) >= int(r["covered"])
        means = [
            np.mean([float(c[method]) for c in group if c["aspect"] == a])
            for a in {c["aspect"] for c in group}
        ]
        assert np.mean(means) == pytest.approx(float(r["map"]), abs=1.1e-6)
        if r["aspect"] == "mean" and method in {"protloom", "mlp", "proteinfer", "knn", "esm"}:
            assert f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" in readme


def test_paired_intervals_and_shared_coverage():
    rows = read(DEST / "scores.csv")
    scores = {(r["category"], r["aspect"], r["method"]): r for r in rows}
    assert len(scores) == len(rows)
    for (task, aspect, method), r in scores.items():
        ref = scores[task, aspect, "protloom"]
        for metric in ["fmax", "map"]:
            difference = float(ref[metric]) - float(r[metric])
            assert float(r[metric + "_delta"]) == pytest.approx(difference, abs=1.1e-6)
        if r["adjusted_map_low"]:
            assert aspect == "mean" and method in {"knn", "mlp", "proteinfer", "sequence"}
            assert float(r["adjusted_map_low"]) <= float(r["map_low"])
            assert float(r["adjusted_map_high"]) >= float(r["map_high"])
    for row in read(DEST / "common.csv"):
        group = row["category"], row["aspect"]
        assert scores[*group, "protloom"]["covered"] == row["queries"]
        assert scores[*group, row["method"]]["covered"] == row["common"]
        assert bool(row["comparator_map"]) == bool(int(row["common"]))
    assert "99.55%" in "".join(ElementTree.parse(DEST / "effects.svg").getroot().itertext())
