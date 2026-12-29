"""Audit the published cohort and recompute the ranking summaries without weights."""

import csv
import json
from collections import defaultdict

import numpy as np
import pytest

from benchmarks.cohort import BUNDLE, DEST, panels
from benchmarks.predict import METHODS
from benchmarks.report import RESULTS, ranking
from protloom.data.snapshots import sha256_file


def rows(file):
    with (RESULTS / file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_known_terms_abstention_and_missing_outputs():
    ap, recall, covered, _ = ranking({"seen": 1.0, "a": 0.5, "b": 0.5}, {"b", "unseen"}, {"seen"})
    assert (ap, recall, covered) == (0.25, 0.5, 1.0)
    assert ranking({}, {"unseen"}, set())[:3] == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="previously known"):
        ranking({"t": 1.0}, {"t"}, {"t"})


def test_frozen_cohort_and_routing():
    manifest = json.loads((DEST / "sources.json").read_text())
    assert manifest["bundle_sha256"] == sha256_file(BUNDLE)
    assert manifest["excluded_sha256"] == sha256_file(DEST / "excluded.txt")
    excluded = set((DEST / "excluded.txt").read_text().split())
    cohort = rows("queries.csv")
    assert len({r["accession"] for r in cohort}) == manifest["proteins"]
    assert (
        len({(r["accession"], r["aspect"]) for r in cohort}) == len(cohort) == manifest["queries"]
    )
    limits = {name: (cut, end) for name, _, _, cut, end in panels()}
    heads = json.loads(BUNDLE.read_text())["models"]
    for r in cohort:
        assert r["accession"] not in excluded
        assert r["head"] in heads and r["head"].startswith(r["aspect"] + "-")
        assert r["head"].endswith("full") == (r["snapshot_knowledge"] != "PK")
        assert len(set(r["targets"].split("|"))) == int(r["new_terms"])
        assert set(r["targets"].split("|")).isdisjoint(r["prior_terms"].split("|"))
        assert (r["knowledge"] == "PK") == bool(r["prior_terms"])
        if r["knowledge"] == "NK":
            assert r["snapshot_knowledge"] == "NK"
        start, end = limits[r["species"]]
        assert start < r["first_date"] <= end


def test_report_agrees_with_query_metrics():
    groups = defaultdict(list)
    queries = rows("queries.csv")
    for r in queries:
        if r["species"] == "pombe":
            groups["PomBase"].append(r)
            continue
        for k in ["GOA", r["aspect"], r["knowledge"], r["species"]]:
            groups[k].append(r)
        if r["snapshot_knowledge"] == "NK":
            groups["no_snapshot_labels"].append(r)
        if "GO_REF:" not in r["evidence"]:
            groups["PMID_only"].append(r)
    readme = (DEST.parent / "README.md").read_text(encoding="utf8")
    scores = rows("scores.csv")
    assert {(r["group"], r["method"]) for r in scores} == {(g, m) for g in groups for m in METHODS}
    for s in scores:
        items = groups[s["group"]]
        if s["group"] == "GOA":
            assert f"{float(s['map']):.4f}" in readme
            assert f"{float(s['fmax']):.4f}" in readme
            assert f"{float(s['recall20']):.1%}" in readme
        assert len(items) == int(s["queries"])
        assert sum(int(r["new_terms"]) for r in items) == int(s["terms"])
        for metric, field in (("map", "ap"), ("recall20", "r20")):
            values = [float(r[s["method"] + "_" + field]) for r in items]
            assert float(s[metric]) == pytest.approx(np.mean(values), abs=6e-7)
    runtime = rows("runtime.csv")
    assert {r["method"] for r in runtime} == set(METHODS)
    for r in runtime:
        assert int(r["queries"]) == len(queries)
        assert float(r["ms_per_protein"]) == pytest.approx(
            1000 * float(r["seconds"]) / int(r["proteins"]), abs=0.001
        )
