"""Fit the GO heads offline and verify the exported inference weights."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from protloom.data.snapshots import Snapshot, sha256_file
from protloom.mlp import FOLDS, forward, model_key, model_path, sequence_fold
from protloom.ontology import Aspect


def train_model(x, labels, *, seed=0, device="cpu"):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(x.shape[1], 512),
        nn.LayerNorm(512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, labels.shape[1]),
    )
    prior = torch.tensor(np.asarray(labels.sum(axis=0)).ravel(), dtype=torch.float32)
    with torch.no_grad():
        model[-1].bias.copy_(torch.logit((prior + 0.5) / (labels.shape[0] + 1)))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    objective = nn.BCEWithLogitsLoss()
    train = torch.from_numpy(x)
    mu = train.mean(0)
    sd = train.std(0).clamp_min(1e-6)
    train = ((train - mu) / sd).to(device)
    dense = None
    if device == "cuda":
        dense = torch.from_numpy(labels.astype(np.uint8).toarray()).to(device)
    for _ in range(20):
        for idx in torch.randperm(len(train)).split(256):
            if dense is None:
                y = torch.from_numpy(labels[idx.numpy()].toarray()).float()
            else:
                idx = idx.to(device)
                y = dense[idx].float()
            optimizer.zero_grad()
            loss = objective(model(train[idx]), y)
            loss.backward()
            optimizer.step()
    return model.cpu().eval(), mu, sd


def fit_head(snapshot: Snapshot, aspect: Aspect, rows: np.ndarray, path: Path, device: str) -> dict:
    import torch

    start = time.perf_counter()
    labels = snapshot.labels.propagated[rows]
    cols = np.flatnonzero(
        (snapshot.term_aspect == aspect) & (np.asarray(labels.sum(axis=0)).ravel() > 0)
    )
    if len(rows) < 2 or not len(cols):
        raise ValueError("Insufficient training data")
    x = snapshot.vectors.vectors(rows)
    model, mu, sd = train_model(x, labels[:, cols], device=device)
    params = {name: v.numpy() for name, v in model.state_dict().items()}
    params.update(mean=mu.numpy(), sd=sd.numpy(), terms=snapshot.term_ids[cols])
    with torch.inference_mode():
        probes = x[:8]
        expected = model((torch.from_numpy(probes) - mu) / sd).sigmoid().numpy()
    if not np.isfinite(expected).all():
        raise ValueError("Nonfinite network output")
    np.savez(path, **params)
    with np.load(path, allow_pickle=False) as data:
        exported = dict(data)
    observed = np.stack([forward(exported, v) for v in probes])
    np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=1e-5)
    return dict(
        rows=len(rows),
        outputs=len(cols),
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
        seconds=round(time.perf_counter() - start, 3),
        max_error=float(np.abs(observed - expected).max()),
    )


def training_splits(snapshot: Snapshot):
    folds = np.fromiter((sequence_fold(h) for h in snapshot.row_sequence_hash), dtype=np.int8)
    for aspect in Aspect:
        eligible = np.flatnonzero(snapshot.aspect_annotated[aspect])
        for fold in (None, *range(FOLDS)):
            rows = eligible if fold is None else eligible[folds[eligible] != fold]
            yield model_key(aspect, fold), aspect, rows


def train_bundle(snapshot: Snapshot, root: Path, device: str) -> dict:
    import torch

    folder = model_path(root, snapshot)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if manifest.exists():
        raise FileExistsError("This snapshot already has a completed model bundle")
    details = {}
    for key, aspect, rows in training_splits(snapshot):
        print(f"Training {key} on {len(rows)} references", flush=True)
        details[key] = fit_head(snapshot, aspect, rows, folder / f"{key}.npz", device)
        print(key, details[key], flush=True)
    info = dict(
        snapshot=snapshot.id,
        manifest_sha256=folder.name,
        encoder=snapshot.manifest.encoder.fingerprint,
        folds=FOLDS,
        seed=0,
        device=device,
        torch=str(torch.__version__),
        models=details,
    )
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(info, indent=2) + "\n", encoding="utf8", newline="\n")
    pending.replace(manifest)
    return info


if __name__ == "__main__":
    import argparse

    from protloom.data.snapshots import active_snapshot_id, snapshot_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("models", type=Path)
    args = parser.parse_args()
    active = active_snapshot_id(args.reference)
    if not active:
        parser.error("No active snapshot")
    reference = Snapshot(snapshot_path(args.reference, active), verify=True)
    try:
        train_bundle(reference, args.models, "cpu")
    finally:
        reference.close()
