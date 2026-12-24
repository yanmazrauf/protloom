import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from benchmarks.validation.cohort import DEST, EXCLUDED, LIMIT, select, settings, split_families
from benchmarks.validation.report import METHODS, family_groups, restricted_map


def test_alignment_filter_blocks_previous_queries_duplicates_and_reference_hits():
    labels = {a: ["t"] for a in ("MF", "BP", "CC")}
    pool = {
        "previous": ["dev"],
        "eligible": dict.fromkeys(["q", "old", "duplicate"], labels),
        "taxon": {"q": 1, "old": 1, "duplicate": 1},
        "seq": {
            "dev": "AAA",
            "duplicate": "AAA",
            "old": "AAQ",
            "q": "CCC",
            "copy": "CCC",
            "hit": "CCG",
            "ref": "TTT",
        },
        "known": dict.fromkeys(["q", "copy", "hit", "ref"]),
    }
    targets, reference = select(pool, ["old dev", "q hit"])
    assert targets == {"q": labels}
    assert reference == {"ref"}


def test_family_exclusion_distinguishes_missing_and_new_domains():
    pool = {"previous": ["dev"], "seq": dict.fromkeys("abcxy", "AAA")}
    pfam = {"a": ["F"], "b": ["G"], "dev": ["F"], "x": ["G", "H"], "y": ["I"]}
    chosen = {"a": {}, "b": {}, "c": {}}
    data = split_families(pool, chosen, {"x", "y"}, pfam)
    assert data["reference"] == ["y"]
    assert data["novel"] == ["b"]
    groups = family_groups(list("abxyc"), pfam | {"c": [], "a": ["H"]})
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 3


def test_historical_scores_match_protein_records():
    def rows(p: Path):
        with p.open() as handle:
            return list(csv.DictReader(handle))

    earlier = set(EXCLUDED.read_text().split())
    earlier.update(r["accession"] for r in rows(EXCLUDED.parent / "targets.csv"))
    earlier.update((DEST / "excluded.txt").read_text().split())
    manifest = json.loads((DEST / "manifest.json").read_text())
    assert manifest["method"] == settings().fingerprint()
    assert manifest["previous_method"] != manifest["method"]
    targets = rows(DEST / "targets.csv")
    ids = {r["accession"] for r in targets}
    assert len(ids) == manifest["targets"] and not ids & earlier
    assert len({r["accession"] for r in targets if r["novel"] == "1"}) == manifest["novel"]
    assert Counter(r["outcome"] for r in targets) == manifest["outcomes"]
    scores = rows(DEST / "scores.csv")
    assert len(scores) == len(METHODS) * 3 * 2
    for score in scores:
        group = [
            r
            for r in targets
            if r["aspect"] == score["aspect"] and (score["sample"] == "all" or r["novel"] == "1")
        ]
        assert 0 <= float(score["reach"]) <= 1
        assert 0 < len(group) <= LIMIT
        assert all(float(r["current_s"]) > 0 and float(r["previous_s"]) > 0 for r in group)
        assert len(group) == len({r["accession"] for r in group}) == int(score["n"])
        assert sum(int(r["positives"]) for r in group) == int(score["positives"])
        assert np.mean([float(r[score["method"]]) for r in group]) == pytest.approx(
            float(score["map"]), abs=1e-6
        )


def test_validation_tables_report_published_point_estimates():
    with (DEST / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    report = (DEST / "README.md").read_text(encoding="utf8")
    readme = Path("README.md").read_text(encoding="utf8")
    for sample in ("all", "novel"):
        for method in METHODS:
            group = [r for r in rows if r["method"] == method and r["sample"] == sample]
            assert [r["aspect"] for r in group] == ["MF", "BP", "CC"]
            cells = " | ".join(f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" for r in group)
            assert cells in report
            if sample == "all" and method in {"protloom", "previous", "knn", "mlp", "proteinfer"}:
                assert cells in readme


def test_restricted_ranking_keeps_unreachable_positives_in_denominator():
    values = np.array([[0.9, 0.8, 0.7]])
    support = np.array([[0, 0, 1]])
    truth = np.array([[False, True, True]])
    assert restricted_map(values, support, truth) == 0.5
