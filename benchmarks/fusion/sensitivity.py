"""Check species weighting and apply the locked rule to the two earlier cohorts."""

import csv
import json

import numpy as np

from benchmarks.ablation.cohort import CAFA, CATEGORIES, SNAPSHOT
from benchmarks.comparison.report import matrices, write
from benchmarks.fusion.select import blend
from benchmarks.fusion.train import DEST
from benchmarks.metrics import average_precision, curves, fmax
from benchmarks.transfer.cohort import ROOT as DEVELOPMENT
from benchmarks.transfer.cohort import previous
from benchmarks.transfer.report import predictions
from protloom.ontology import ROOTS, Aspect, Ontology

MODELS = ("protloom", "mlp", "fusion")


def species():
    with (DEST / "targets.csv").open() as handle:
        cases = list(csv.DictReader(handle))
    rows = []
    for name in sorted({c["organism"] for c in cases}):
        group = [c for c in cases if c["organism"] == name]
        cells = {(c["category"], c["aspect"]) for c in group}
        row = dict(organism=name, queries=len(group), cells=len(cells))
        for method in MODELS:
            row[method] = np.mean([float(c[method]) for c in group])
            row[method + "_balanced"] = np.mean(
                [
                    np.mean(
                        [float(c[method]) for c in group if (c["category"], c["aspect"]) == key]
                    )
                    for key in sorted(cells)
                ]
            )
        rows.append(row)
    write("species.csv", rows, DEST)


def main():
    species()
    weight = json.loads((DEST / "selection.json").read_text())["weight"]
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    cases = previous() + json.loads((DEVELOPMENT / "cases.json").read_text())
    rows = []
    for split in ("test", "reserve"):
        for category in CATEGORIES:
            values = []
            n = 0
            for aspect in Aspect:
                if split == "reserve" and aspect == Aspect.MF:
                    continue
                group = [
                    c
                    for c in cases
                    if c["category"] == category
                    and c["aspect"] == aspect.value
                    and c["split"] == split
                ]
                if not group:
                    continue
                n += len(group)
                (_, t, y), (_, m, _) = matrices(
                    group,
                    graph,
                    aspect,
                    toi,
                    methods=("protloom", "mlp"),
                    source=predictions,
                    root=DEVELOPMENT,
                )
                values.append(
                    [
                        (
                            fmax(curves(x, y), np.ones((1, len(group))))[0],
                            np.mean([average_precision(s, r) for s, r in zip(x, y, strict=True)]),
                        )
                        for x in (t, m, blend(t, m, weight))
                    ]
                )
            if n:
                for method, (f, ap) in zip(MODELS, np.mean(values, axis=0), strict=True):
                    rows.append(
                        dict(
                            split=split, category=category, method=method, queries=n, fmax=f, map=ap
                        )
                    )
    write("earlier.csv", rows, DEST)


if __name__ == "__main__":
    main()
