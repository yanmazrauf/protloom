"""Run the published ProteInfer GO network in its separate TensorFlow environment."""

import hashlib
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path("data/prospective")
ARCHIVE = ROOT / "proteinfer.tar.gz"
SHA256 = "84365b86394b388ea0448698957a1d27f96ee9f468ab8ed6d495edb3b5956f3c"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def main():
    root = ROOT
    with ARCHIVE.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the published GO model 13703706")
    with tarfile.open(ARCHIVE) as archive:
        archive.extractall(root / "proteinfer", filter="data")
    folder = next((root / "proteinfer").glob("*/saved_model.pb")).parent
    rows = (root / "targets.fa").read_text().splitlines()
    basis = dict(zip(ALPHABET, np.eye(20, dtype=np.float32), strict=True))
    basis["U"] = basis["C"]
    basis["X"] = basis["O"] = np.full(20, 0.05, dtype=np.float32)
    basis["B"] = (basis["D"] + basis["N"]) / 2
    basis["Z"] = (basis["E"] + basis["Q"]) / 2
    config = tf.compat.v1.ConfigProto(
        intra_op_parallelism_threads=3, inter_op_parallelism_threads=1
    )
    with tf.compat.v1.Session(graph=tf.Graph(), config=config) as session:
        tf.compat.v1.saved_model.loader.load(session, ["serve"], str(folder))
        terms = session.run("label_vocab:0").astype(str)
        scores = {}
        elapsed = []
        for header, seq in zip(rows[::2], rows[1::2], strict=True):
            start = time.perf_counter()
            feed = {
                "batched_one_hot_sequences_placeholder:0": np.stack([basis[c] for c in seq])[None],
                "sequence_length_placeholder:0": [len(seq)],
            }
            scores[header[1:]] = session.run("confidences:0", feed)[0]
            elapsed.append(time.perf_counter() - start)
    (root / "proteinfer-time.json").write_text(json.dumps(elapsed))
    print(len(scores), len(terms), terms[:3], flush=True)
    np.savez(root / "proteinfer.npz", terms=terms, **scores)


if __name__ == "__main__":
    main()
