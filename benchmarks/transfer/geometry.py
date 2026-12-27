"""Measure reference concentration and the effect of filtering after retrieval."""

import numpy as np

from benchmarks.comparison.report import write
from benchmarks.transfer.cohort import DEST
from benchmarks.transfer.train import SNAPSHOT, design
from protloom.config import WHITENING_RIDGE, MethodConfig
from protloom.data.snapshots import Snapshot
from protloom.data.vectors import build_index
from protloom.ontology import Aspect


def main():
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        cases, ids, rows, exclude = design(snap)
        query = dict(zip(ids, rows, strict=True))
        reference = np.flatnonzero(~exclude)
        index = build_index(snap.vectors.vectors(reference))
        summary = []
        for aspect in Aspect:
            eligible = snap.aspect_annotated[aspect]
            x = snap.vectors.vectors(np.flatnonzero(eligible & ~exclude))
            x -= x.mean(axis=0)
            spectrum = np.linalg.eigvalsh(x.T @ x / len(x))
            transformed = spectrum / (spectrum + WHITENING_RIDGE)
            targets = [
                query[c["accession"]]
                for c in cases
                if c["split"] == "test" and c["category"] != "PK" and c["aspect"] == aspect.value
            ]
            sims, idx = index.search(
                snap.vectors.vectors(np.array(targets)), MethodConfig().candidates.neighbors
            )
            counts = (eligible[reference[idx]] & (sims > 0)).sum(1)
            summary.append(
                dict(
                    aspect=aspect.value,
                    queries=len(targets),
                    reference=len(x),
                    mean_eligible=counts.mean(),
                    top10_variance=spectrum[-10:].sum() / spectrum.sum(),
                    transformed_top10_variance=transformed[-10:].sum() / transformed.sum(),
                )
            )
        write("geometry.csv", summary, DEST)
    finally:
        snap.close()


if __name__ == "__main__":
    main()
