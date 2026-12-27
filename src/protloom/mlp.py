"""Snapshot-bound GO classifiers. Serving uses only NumPy and SciPy."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit

from protloom.data.snapshots import Snapshot, sha256_file
from protloom.ontology import Aspect, Ontology

FOLDS = 5
MLP_WEIGHT = 0.75
MODEL_NAME = "ProtLoom:transfer-mlp"


def sequence_fold(digest: str) -> int:
    return int(digest, 16) % FOLDS


def model_path(root: Path, snapshot: Snapshot) -> Path:
    return root / "fusion" / snapshot.id / sha256_file(snapshot.path / "manifest.json")


def model_key(aspect: Aspect, fold: int | None) -> str:
    return f"{aspect.value}-{'full' if fold is None else fold}"


def forward(model: dict[str, np.ndarray], vector: np.ndarray) -> np.ndarray:
    x = (vector - model["mean"]) / model["sd"]
    h = model["0.weight"] @ x + model["0.bias"]
    h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
    h = np.maximum(0, h * model["1.weight"] + model["1.bias"])
    return expit(model["4.weight"] @ h + model["4.bias"])


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Scores:
    key: str
    raw: dict[str, float]
    propagated: dict[str, float]


def route(snapshot: Snapshot, aspect: Aspect, excluded: np.ndarray) -> str:
    """Only use a head whose training set excluded every matching sequence."""
    training = excluded[snapshot.aspect_annotated[aspect][excluded]]
    folds = {sequence_fold(snapshot.row_sequence_hash[i]) for i in training}
    if len(folds) > 1:
        raise ModelError("Incompatible training exclusions")
    return model_key(aspect, next(iter(folds), None))


def propagation_edges(graph: Ontology, cols: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    edges = [
        (j, cols[parent])
        for t, j in cols.items()
        for parent in graph.ancestors(t)
        if parent in cols
    ]
    source, dest = np.asarray(edges, dtype=np.intp).reshape(-1, 2).T
    return source, dest


class Reranker:
    def __init__(self, snapshot: Snapshot, root: Path):
        self.snapshot = snapshot
        self.folder = model_path(root, snapshot)
        path = self.folder / "manifest.json"
        self.digest = sha256_file(path)
        info = json.loads(path.read_text(encoding="utf8"))
        expected = {model_key(a, f) for a in Aspect for f in (None, *range(FOLDS))}
        if (
            info["manifest_sha256"] != self.folder.name
            or info["snapshot"] != snapshot.id
            or info["folds"] != FOLDS
            or info["encoder"] != snapshot.manifest.encoder.fingerprint
            or set(info["models"]) != expected
        ):
            raise ModelError("Classifier metadata does not match the reference")
        self.models = info["models"]
        self.load = lru_cache(maxsize=6)(self._load)

    def fingerprint(self, transfer: str) -> str:
        return hashlib.sha256(
            f"{MODEL_NAME}/{transfer}/{MLP_WEIGHT}/{self.digest}".encode()
        ).hexdigest()[:16]

    def _load(self, key: str):
        path = self.folder / f"{key}.npz"
        if sha256_file(path) != self.models[key]["sha256"]:
            raise ModelError("Classifier checksum mismatch")
        with np.load(path, allow_pickle=False) as weights:
            params = dict(weights)
        cols = {str(t): j for j, t in enumerate(params.pop("terms"))}
        if len(cols) != self.models[key]["outputs"] or any(
            self.snapshot.ontology.aspect(t).value != key.split("-")[0] for t in cols
        ):
            raise ModelError("Classifier vocabulary mismatch")
        return params, cols, propagation_edges(self.snapshot.ontology, cols)

    def score(self, aspect: Aspect, vector: np.ndarray, excluded: np.ndarray) -> Scores:
        key = route(self.snapshot, aspect, excluded)
        params, cols, (children, parents) = self.load(key)
        values = forward(params, vector)
        if not np.isfinite(values).all() or len(values) != len(cols):
            raise ModelError("Invalid classifier output")
        raw = dict(zip(cols, values.tolist(), strict=True))
        np.maximum.at(values, parents, values[children])
        return Scores(key, raw, dict(zip(cols, values.tolist(), strict=True)))
