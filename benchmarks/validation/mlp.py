"""Supervised multilabel control trained only on the filtered reference proteins."""

import json

import numpy as np
import torch

from benchmarks.validation.cohort import ROOT, SNAPSHOT
from protloom.data.snapshots import Snapshot
from protloom.data.vectors import normalize_vectors
from protloom.ontology import Aspect
from protloom.training import train_model


def fit(x, labels, queries, *, seed=0):
    model, mu, sd = train_model(x, labels, seed=seed)
    with torch.inference_mode():
        return model((torch.from_numpy(queries) - mu) / sd).sigmoid().numpy()


def main():
    data = json.loads((ROOT / "holdout.json").read_text())
    ids = sorted(data["targets"])
    with np.load(ROOT / "query.npz") as vectors:
        queries = normalize_vectors(np.stack([vectors[p] for p in ids]))
    snap = Snapshot(SNAPSHOT, verify=True)
    predictions = []
    terms = []
    try:
        for aspect in Aspect:
            rows = np.flatnonzero(snap.aspect_annotated[aspect])
            cols = np.flatnonzero((snap.term_aspect == aspect) & (snap.term_count > 0))
            labels = snap.labels.propagated[rows][:, cols]
            if not labels.sum(axis=0).all():
                raise ValueError("Training vocabulary includes unsupported terms")
            print(aspect, len(rows), len(cols), flush=True)
            predictions.append(fit(snap.vectors.vectors(rows), labels, queries))
            terms.extend(snap.term_ids[cols])
    finally:
        snap.close()
    scores = np.hstack(predictions)
    np.savez(ROOT / "mlp.npz", terms=terms, **dict(zip(ids, scores, strict=True)))


if __name__ == "__main__":
    main()
