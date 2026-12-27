"""Fit the fixed MLP comparator with all study proteins withheld together."""

import json

import numpy as np

from benchmarks.ablation.cohort import SNAPSHOT
from benchmarks.comparison.predict import mlp
from benchmarks.transfer.cohort import ROOT, previous
from protloom.data.snapshots import Snapshot


def design(snap):
    cases = previous() + json.loads((ROOT / "cases.json").read_text())
    ids = sorted({c["accession"] for c in cases})
    rows = np.array([snap.store.protein_by_identifier(p).vector_row for p in ids])
    hashes = snap.row_sequence_hash[rows]
    if len(set(hashes)) != len(ids):
        raise ValueError("Duplicate study sequences")
    exclude = np.isin(snap.row_sequence_hash, hashes)
    return cases, ids, rows, exclude


if __name__ == "__main__":
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        _, ids, rows, exclude = design(snap)
        mlp(snap, ids, rows, exclude, 0, root=ROOT)
    finally:
        snap.close()
