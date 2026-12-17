import csv
import json
from pathlib import Path

from protloom.config import MethodConfig
from protloom.ontology import Aspect
from research.cafa5 import EXCLUDED, SIZE, config, sample_key

HERE = EXCLUDED.parent


def test_holdout_excludes_prior_targets_and_uses_production_settings():
    excluded = set(EXCLUDED.read_text().split())
    manifest = json.loads((HERE / "manifest.json").read_text())
    assert manifest["method_fingerprint"] == MethodConfig().fingerprint()
    with (HERE / "targets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for aspect in Aspect:
        assert MethodConfig.model_validate(config(aspect).method) == MethodConfig()
        group = [row for row in rows if row["aspect"] == aspect.value]
        ids = {row["accession"] for row in group}
        assert len(ids) == SIZE and not ids.intersection(excluded)
        assert len({sample_key(p) for p in ids}) == SIZE
        for method in {row["method"] for row in group}:
            labels = [row["accession"] for row in group if row["method"] == method]
            assert set(labels) == ids and len(labels) == SIZE


def test_readme_reports_the_published_scores():
    readme = Path("README.md").read_text(encoding="utf-8")
    with (HERE / "scores.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for method in {row["method"] for row in rows}:
        group = [r for r in rows if r["method"] == method]
        assert [r["aspect"] for r in group] == [a.value for a in Aspect]
        cells = [f"{float(r['fmax']):.3f} / {float(r['map']):.3f}" for r in group]
        assert " | ".join(cells) in readme
