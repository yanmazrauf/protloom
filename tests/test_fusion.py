import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.fusion.cohort import SPECIES
from benchmarks.fusion.report import METHODS, arrays, top20
from benchmarks.fusion.select import GRID, blend
from benchmarks.fusion.train import DEST
from benchmarks.metrics import average_precision
from benchmarks.transfer.cohort import DEST as PREVIOUS
from protloom.config import MethodConfig
from research.cafa5 import TAXA


def test_reranking_retains_support_and_preserves_inputs():
    t = np.array([0.4, 0.2, 0])
    m = np.array([0, 0.8, 1.0])
    combined = blend(t, m, 0.75)
    np.testing.assert_allclose(combined, [0.1, 0.65, 0])
    assert blend(t, m, 0.75, restrict=False)[2] == 0.75
    assert t.tolist() == [0.4, 0.2, 0] and m.tolist() == [0, 0.8, 1.0]


def test_missing_output_classes_remain_in_the_denominator():
    group = [{"truth": ["A", "C"]}, {"truth": ["C"]}]
    keep, y = arrays(group, ["A", "B"], {"A", "C"})
    assert keep.tolist() == [0]
    np.testing.assert_array_equal(y, [[True, True], [False, True]])
    assert average_precision(np.array([1.0, 0]), y[0]) == 0.5
    assert average_precision(np.array([1.0, 0]), y[1]) == 0


def read(path):
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_fusion_cohort_and_selection():
    info = json.loads((DEST / "manifest.json").read_text())
    selection = json.loads((DEST / "selection.json").read_text())
    cases = read(DEST / "targets.csv")
    prior = read(PREVIOUS / "targets.csv")
    assert set(SPECIES).isdisjoint(TAXA)
    assert {c["organism"] for c in cases} == set(SPECIES.values())
    assert {c["accession"] for c in cases}.isdisjoint(c["accession"] for c in prior)
    assert len({c["accession"] for c in cases}) == info["proteins"]
    assert len(cases) == info["queries"] == len({(c["accession"], c["aspect"]) for c in cases})
    assert sum(int(c["positives"]) for c in cases) == info["positives"]
    assert selection["method"] == info["method"] == MethodConfig().transfer_fingerprint()
    assert (
        selection["weight"]
        == info["weight"]
        == max(GRID, key=lambda k: selection["selection_map"][str(k)])
    )
    assert selection["queries"] == sum(c["split"] == "selection" for c in prior)


def test_fusion_paired_scores_and_costs():
    cases = read(DEST / "targets.csv")
    scores = read(DEST / "scores.csv")
    assert len(scores) == 13 * len(METHODS)
    assert sum(r["confidence"] == "0.975" for r in scores) == 2
    readme = Path("README.md").read_text(encoding="utf-8")
    for row in scores:
        group = [
            c
            for c in cases
            if row["category"] in (c["category"], "all") and row["aspect"] in (c["aspect"], "mean")
        ]
        assert len(group) == int(row["queries"])
        cells = {(c["category"], c["aspect"]) for c in group}
        means = [
            np.mean([float(c[row["method"]]) for c in group if (c["category"], c["aspect"]) == key])
            for key in cells
        ]
        assert np.mean(means) == pytest.approx(float(row["map"]), abs=1.1e-6)
        if row["aspect"] == "mean" and row["method"] in METHODS[:3]:
            assert f"{float(row['fmax']):.3f} / {float(row['map']):.3f}" in readme
    costs = read(DEST / "cost.csv")
    assert {r["method"] for r in costs} == set(METHODS[:3])
    assert all(
        0 < float(r["median_ms"]) <= float(r["p95_ms"]) and int(r["calls"]) == 540 for r in costs
    )


def test_top20_excludes_zero_scores_and_resolves_ties_by_identifier():
    scores = np.ones(23)
    scores[-1] = 0
    truth = np.zeros(23, dtype=bool)
    truth[[0, 21, 22]] = True
    order = np.arange(22, -1, -1)
    assert top20(scores, truth, order) == 1
    assert top20(scores * 0, truth, order) == 0
    truth[0] = False
    assert top20(scores, truth, np.arange(23)) == 0
