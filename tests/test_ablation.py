import csv
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.ablation.cohort import DEST, previous_targets
from benchmarks.ablation.report import METHODS, select
from protloom.config import MethodConfig


def test_selection_rule_keeps_thresholds_distinct():
    assert select(0.02, 0.009) == "transfer"
    assert select(0.021, 0) == "tabicl"
    assert select(0, 0.01) == "tabicl"


def test_ablation_disjointness_and_reported_scores():
    with (DEST / "targets.csv").open() as handle:
        targets = list(csv.DictReader(handle))
    with (DEST / "scores.csv").open() as handle:
        scores = list(csv.DictReader(handle))
    manifest = json.loads((DEST / "manifest.json").read_text())
    assert manifest["transfer"] == MethodConfig().transfer_fingerprint()
    selection = {r["accession"] for r in targets if r["split"] == "selection"}
    test = {r["accession"] for r in targets if r["split"] == "test"}
    assert len(selection) == manifest["selection"] and len(test) == manifest["test"]
    assert not selection & test and not (selection | test) & previous_targets()
    assert len(targets) == len({(r["accession"], r["aspect"]) for r in targets})
    assert all((r["category"] == "NK") == (r["visible"] == "0") for r in targets)
    assert "](benchmarks/ablation)" in Path("README.md").read_text(encoding="utf8")
    readme = (DEST / "README.md").read_text(encoding="utf8")
    for score in scores:
        group = [
            r
            for r in targets
            if r["split"] == score["split"] and r["category"] == score["category"]
        ]
        if score["aspect"] == "mean":
            if score["split"] == "selection":
                assert (
                    select(float(score["fmax_delta"]), float(score["map_delta"]))
                    == score["selected"]
                )
            else:
                for method in METHODS:
                    fmax = float(score[method + "_fmax"])
                    ap = float(score[method + "_map"])
                    assert f"{fmax:.3f} / {ap:.3f}" in readme
        else:
            group = [r for r in group if r["aspect"] == score["aspect"]]
        assert int(score["n"]) == len(group)
        assert score["selected"] == manifest["selected"][score["category"]]
        for method in METHODS:
            times = [float(r[method + "_s"]) for r in group]
            assert min(times) > 0 and np.median(times) == pytest.approx(
                float(score[method + "_median_s"]), abs=1.1e-6
            )
            values = [
                np.mean([float(r[method + "_ap"]) for r in group if r["aspect"] == aspect])
                for aspect in sorted({r["aspect"] for r in group})
            ]
            assert np.mean(values) == pytest.approx(float(score[method + "_map"]), abs=1.1e-6)
