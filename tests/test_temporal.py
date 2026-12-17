import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.temporal.report import HERE, NAMES, hit_counts
from protloom.config import MethodConfig
from protloom.ontology import Aspect, Ontology
from research import temporal


def test_hits_distinguish_missing_terms_from_targets_with_no_matches():
    truth = np.array([[True, True], [True, False], [True, False]])
    scores = np.array([[0.2, 0.5], [0.0, 0.5], [0.0, 0.0]])
    assert hit_counts(scores, truth) == (2, 2)


def test_before_and_after_files_are_date_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(temporal, "SOURCES", tmp_path)
    for period in ("before", "after"):
        path = tmp_path / f"mouse-{period}.gaf.gz"
        with gzip.open(path, "wt") as out:
            out.write("!date-generated: 2026-11-05 03:11\n")
        with pytest.raises(ValueError, match="archive date"):
            temporal.dated_gaf("mouse", period)


def test_future_terms_use_only_later_experimental_assertions(tmp_path):
    graph = Ontology.from_lines(
        ["[Term]", "id: GO:0000001", "name: example", "namespace: biological_process"]
    )
    path = tmp_path / "labels.gaf.gz"
    with gzip.open(path, "wt") as out:
        for protein, date, code, relation in [
            ("A", "20261104", "IDA", "involved_in"),
            ("B", "20261105", "IDA", "involved_in"),
            ("C", "20261202", "IMP", "involved_in"),
            ("D", "20261203", "IDA", "involved_in"),
            ("E", "20261108", "IEA", "involved_in"),
            ("F", "20261108", "IDA", "NOT|involved_in"),
            ("G", "20261108", "IDA", "involved_in"),
        ]:
            out.write(
                f"UniProtKB\t{protein}\tname\t{relation}\tGO:0000001\tPMID:1\t{code}"
                f"\t\tP\t\t\tprotein\ttaxon:10090\t{date}\tGOA\t\t\n"
            )
    assert temporal.future_terms(path, set("ABCDEF"), graph) == {
        "B": {"GO:0000001"},
        "C": {"GO:0000001"},
    }


def test_benchmark_uses_the_production_ensemble():
    method = temporal.settings()
    assert method == MethodConfig()
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert method.fingerprint() == manifest["method_fingerprint"]
    for aspect in Aspect:
        run = temporal.config(aspect)
        assert run.methods == list(NAMES)
        assert MethodConfig.model_validate(run.method) == method
    assert method.model.n_estimators == 8
    assert method.context.policy == "adaptive"


def test_readme_reports_the_published_scores():
    readme = Path("README.md").read_text(encoding="utf-8")
    with (HERE / "scores.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for aspect in Aspect:
        group = [r for r in rows if r["aspect"] == aspect.value]
        assert [r["method"] for r in group] == list(NAMES.values())
        cells = [f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" for r in group]
        expected = " | ".join([f"({aspect.value})", group[0]["targets"], *cells])
        assert expected in readme
