"""Supervised multilabel control trained only on the filtered reference proteins."""

import json

import numpy as np
import torch
from torch import nn

from benchmarks.validation.cohort import ROOT, SNAPSHOT
from protloom.data.snapshots import Snapshot
from protloom.data.vectors import normalize_vectors
from protloom.ontology import Aspect


def train_model(x, labels, *, seed=0):
    """A fixed training schedule keeps evaluation labels out of model selection."""
    torch.manual_seed(seed)
    hidden = 512
    model = nn.Sequential(
        nn.Linear(x.shape[1], hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(hidden, labels.shape[1]),
    )
    prior = torch.tensor(np.asarray(labels.sum(axis=0)).ravel(), dtype=torch.float32)
    with torch.no_grad():
        model[-1].bias.copy_(torch.logit((prior + 0.5) / (labels.shape[0] + 1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    objective = nn.BCEWithLogitsLoss()
    train = torch.from_numpy(x)
    mu = train.mean(0)
    sd = train.std(0).clamp_min(1e-6)
    train = (train - mu) / sd
    for _ in range(20):
        for idx in torch.randperm(len(train)).split(256):
            y = torch.from_numpy(labels[idx.numpy()].toarray()).float()
            optimizer.zero_grad()
            loss = objective(model(train[idx]), y)
            loss.backward()
            optimizer.step()
    return model.eval(), mu, sd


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
