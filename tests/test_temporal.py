import gzip

import numpy as np
import pytest

from benchmarks.temporal.report import diagnose
from protloom.ontology import Aspect, Ontology
from research import temporal


def test_ranking_ceiling_counts_misses_and_weights_targets_equally():
    truth = np.array([[True, True], [True, False]])
    model = np.array([[0.2, 0.0], [0.0, 0.5]])
    neighbors = np.array([[0.2, 0.5], [0.9, 0.0]])
    row = diagnose(Aspect.MF, model, neighbors, truth, np.ones((1, 2)))
    assert row[:7] == ["MF", 2, 3, 1, 1, 2, 0.25]
    assert row[8:] == [1.0, 0.0, 0.0, 0.75, 0.75]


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
    assert method.model.n_estimators == 8
    assert method.context.policy == "adaptive"
