"""Choose a single MLP weight from prior development predictions only."""

import json
from collections import defaultdict

import numpy as np

from benchmarks.ablation.cohort import CAFA, CATEGORIES, SNAPSHOT
from benchmarks.comparison.report import matrices
from benchmarks.fusion.train import DEST
from benchmarks.metrics import average_precision
from benchmarks.transfer.cohort import DEST as PRIOR
from benchmarks.transfer.cohort import ROOT as DEVELOPMENT
from benchmarks.transfer.cohort import previous
from benchmarks.transfer.report import predictions
from protloom.config import MethodConfig
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology

GRID = (0.25, 0.5, 0.75)


def blend(transfer, mlp, weight, *, restrict=True):
    scores = (1 - weight) * transfer + weight * mlp
    if restrict:
        scores[transfer == 0] = 0
    return scores


def main():
    cases = [c for c in previous() if c["split"] == "selection"]
    info = json.loads((PRIOR / "manifest.json").read_text())
    if info["method"] != MethodConfig().transfer_fingerprint() or info["mlp"] != sha256_file(
        DEVELOPMENT / "mlp.npz"
    ):
        raise ValueError("Development predictions changed")
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    means = defaultdict(list)
    for category in CATEGORIES:
        for aspect in Aspect:
            group = [c for c in cases if c["category"] == category and c["aspect"] == aspect.value]
            (_, t, y), (_, m, _) = matrices(
                group,
                graph,
                aspect,
                toi,
                methods=("protloom", "mlp"),
                source=predictions,
                root=DEVELOPMENT,
            )
            for w in (0.0, *GRID):
                x = blend(t, m, w)
                means[w].append(
                    np.mean([average_precision(s, r) for s, r in zip(x, y, strict=True)])
                )
    result = {w: float(np.mean(v)) for w, v in means.items()}
    chosen = max(GRID, key=result.get)
    record = dict(
        proteins=len({c["accession"] for c in cases}),
        queries=len(cases),
        selection_map=result,
        weight=chosen,
        method=info["method"],
        reference=info["reference"],
    )
    (DEST / "selection.json").write_text(json.dumps(record, indent=2) + "\n", newline="\n")
    print(record)


if __name__ == "__main__":
    main()
