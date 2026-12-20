"""Exploratory sequence retrieval on the same small, closed gallery for both encoders."""

import argparse
import csv
from pathlib import Path

import duckdb
import numpy as np

from benchmarks.cafa5.report import stratified_draws
from benchmarks.metrics import average_precision, curves, fmax, interval
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.ontology import ROOTS, Aspect
from research.cafa5 import OUTPUT, ROOT, SNAPSHOT, config
from research.datasets.benchmark import read_pairs

MODEL = Path("models/embeddinggemma-2")
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
WEIGHTS = "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"
CACHE = OUTPUT / "embeddinggemma"


def encode(records):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if sha256_file(MODEL / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected EmbeddingGemma 2 weights")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL, local_files_only=True, vision_config=None, audio_config=None, dtype=torch.float32
    ).eval()
    CACHE.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        for i, (_, _, seq, digest) in enumerate(records):
            path = CACHE / f"{digest}.npy"
            if path.exists():
                continue
            text = f"task: sentence similarity | query: {seq}"
            inputs = tokenizer(text, return_tensors="pt", truncation=False)
            hidden = model(**inputs).last_hidden_state
            vector = hidden.mean(dim=1).squeeze(0).numpy()
            if vector.shape != (768,) or not np.isfinite(vector).all():
                raise ValueError("Invalid text embedding")
            np.save(path, vector)
            if i % 50 == 0:
                print(i + 1, len(records), flush=True)


def votes(vectors, labels, k=10):
    """Leave one protein out. Rows are unique sequences in accession order."""
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sim = vectors @ vectors.T
    np.fill_diagonal(sim, -np.inf)
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    weights = np.maximum(0, np.take_along_axis(sim, neighbors, axis=1))
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    return np.stack([w @ labels[idx].toarray() for w, idx in zip(weights, neighbors, strict=True)])


def compare(records, snap):
    organisms, rows, _, digests = zip(*records.values(), strict=True)
    if len(set(digests)) != len(records):
        raise ValueError("Repeated sequence in gallery")
    labels = snap.labels.propagated[list(rows)]
    t5 = snap.vectors.vectors(np.array(rows))
    gemma = np.stack([np.load(CACHE / f"{h}.npy") for h in digests])
    matrices = {"ProtT5": votes(t5, labels), "EmbeddingGemma2": votes(gemma, labels)}
    matrices["Mean"] = (matrices["ProtT5"] + matrices["EmbeddingGemma2"]) / 2
    matrices["ProtT5-20NN"] = votes(t5, labels, k=20)
    ids = list(records)
    toi = set((ROOT / "toi_2025_03.tsv").read_text().split()) - ROOTS
    results = []
    for aspect in Aspect:
        cfg = config(aspect)
        truth = read_pairs(cfg.ground_truth)
        known = read_pairs(cfg.known)
        subset = [i for i, p in enumerate(records) if p in truth]
        draws = stratified_draws(np.array(organisms)[subset])
        aps = {}
        for name, matrix in matrices.items():
            ap, precisions = [], []
            for row in subset:
                p = ids[row]
                eligible = toi - snap.ontology.closure(known[p])
                scores = {
                    str(snap.term_ids[j]): matrix[row, j]
                    for j in np.flatnonzero(matrix[row])
                    if snap.term_aspect[j] == aspect and str(snap.term_ids[j]) in eligible
                }
                terms = sorted(scores.keys() | truth[p])
                actual = np.array([t in truth[p] for t in terms])
                values = np.array([scores.get(t, 0.0) for t in terms])
                ap.append(average_precision(values, actual))
                precisions.append(curves(values[None, :], actual[None, :]))
            f = fmax(np.concatenate(precisions, axis=1), np.ones((1, len(subset))))[0]
            aps[name] = np.array(ap)
            diff = ["", "", ""]
            if name != "ProtT5":
                delta = aps[name] - aps["ProtT5"]
                diff = [round(delta.mean(), 5), *interval(draws @ delta / len(subset))]
            results.append(
                [
                    aspect.value,
                    name,
                    len(records),
                    len(subset),
                    round(f, 5),
                    round(np.mean(ap), 5),
                    *diff,
                ]
            )
        delta = aps["Mean"] - aps["ProtT5-20NN"]
        print(
            aspect.value,
            "Mean minus ProtT5-20NN MAP",
            round(delta.mean(), 5),
            interval(draws @ delta / len(subset)),
        )
    with Path(__file__).with_name("encoders.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "aspect",
                "encoder",
                "gallery",
                "targets",
                "fmax",
                "map",
                "map_delta_vs_prott5",
                "low",
                "high",
            ]
        )
        writer.writerows(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "encode", "compare"])
    stage = parser.parse_args().stage
    if stage == "download":
        from huggingface_hub import snapshot_download

        snapshot_download(
            "google/embeddinggemma-2",
            revision=REVISION,
            local_dir=MODEL,
            allow_patterns=["*.json", "*.safetensors", "*.jinja"],
        )
        return
    ids = {p for a in Aspect for p in config(a).targets.read_text().split()}
    with duckdb.connect(str(SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        data = db.execute(
            "SELECT canonical_accession,organism_id,vector_row,sequence,sequence_sha256 "
            "FROM proteins ORDER BY canonical_accession"
        ).fetchall()
    records = {p: row for p, *row in data if p in ids}
    if set(records) != ids:
        raise ValueError("Incomplete gallery")
    if stage == "encode":
        encode(list(records.values()))
    else:
        snap = Snapshot(SNAPSHOT)
        try:
            compare(records, snap)
        finally:
            snap.close()


if __name__ == "__main__":
    main()
