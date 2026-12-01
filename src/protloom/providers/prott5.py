"""ProtT5-XL-U50 encoder (Rostlab half-precision encoder-only checkpoint).

Preprocessing follows the official ProtTrans example: uppercase residues, map rare and
ambiguous residues U/Z/O/B to X, space-separate residues; the per-protein vector is the
mean over residue-token embeddings only (the trailing ``</s>`` and padding are excluded),
then L2-normalized. Sequences longer than the configured limit are rejected, never
truncated.

Developer commands::

    uv run --extra model python -m protloom.providers.prott5 download --dest models/prott5
    uv run --extra model python -m protloom.providers.prott5 compat --model-dir models/prott5 \
        --sources data/sources --n 64
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from protloom.data.vectors import normalize_vectors

PROTT5_REPO = "Rostlab/prot_t5_xl_half_uniref50-enc"
PROTT5_REVISION = "94a6abc029ae13029317b140b7424e012bf8dfbf"
FINGERPRINT = f"prott5-xl-u50-half-enc@{PROTT5_REVISION[:12]}|xmap-UZOB|mean-residue|l2"
_RARE = re.compile(r"[UZOB]")


class UnsupportedSequenceError(ValueError):
    pass


def preprocess(sequence: str) -> str:
    return " ".join(_RARE.sub("X", sequence.upper()))


class ProtT5Encoder:
    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        import torch
        from transformers import T5EncoderModel, T5Tokenizer

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = T5Tokenizer.from_pretrained(model_dir, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(model_dir)
        # Half precision on GPU as published; float32 on CPU where fp16 matmuls are slow.
        model = model.half() if self.device.startswith("cuda") else model.float()
        self.model = model.to(self.device).eval()

    def encode(self, sequences: list[str], max_length: int, batch_size: int = 4) -> np.ndarray:
        for seq in sequences:
            if len(seq) > max_length:
                raise UnsupportedSequenceError(
                    f"Sequence of length {len(seq)} exceeds the supported limit of {max_length}"
                )
        out = np.zeros((len(sequences), 1024), dtype=np.float32)
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = [preprocess(sequences[i]) for i in idx]
            tokens = self.tokenizer(
                batch, add_special_tokens=True, padding="longest", return_tensors="pt"
            ).to(self.device)
            with self._torch.inference_mode():
                hidden = self.model(
                    input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"]
                ).last_hidden_state
            for j, i in enumerate(idx):
                length = len(sequences[i])
                out[i] = hidden[j, :length].float().mean(dim=0).cpu().numpy()
        return normalize_vectors(out)


def download_model(dest: Path) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=PROTT5_REPO,
            revision=PROTT5_REVISION,
            local_dir=dest,
            allow_patterns=[
                "config.json",
                "pytorch_model.bin",
                "spiece.model",
                "special_tokens_map.json",
                "tokenizer_config.json",
            ],
        )
    )


def compatibility_check(
    encoder: ProtT5Encoder,
    sequences: dict[str, str],
    published: dict[str, np.ndarray],
    max_length: int,
) -> dict[str, object]:
    """Cosine agreement between runtime vectors and published per-protein vectors."""
    shared = sorted(set(sequences) & set(published))
    runtime = encoder.encode([sequences[a] for a in shared], max_length)
    reference = normalize_vectors(np.vstack([published[a] for a in shared]))
    cos = np.einsum("ij,ij->i", runtime, reference)
    return {
        "n": len(shared),
        "mean_cosine": float(cos.mean()),
        "min_cosine": float(cos.min()),
        "p05_cosine": float(np.percentile(cos, 5)),
        "lengths": [len(sequences[a]) for a in shared],
        "fingerprint": FINGERPRINT,
        "accessions_below_0.99": [a for a, c in zip(shared, cos, strict=True) if c < 0.99],
    }


COMPAT_MIN_COSINE = 0.99


def compat_sample(records: list, n: int, max_length: int) -> dict[str, str]:
    """Deterministic sample spanning the length range plus sequences with X/U/Z/O/B."""
    ordered = sorted(
        (r for r in records if len(r.sequence) <= max_length),
        key=lambda r: (len(r.sequence), r.accession),
    )
    step = max(1, len(ordered) // max(n, 1))
    sample = ordered[::step][:n]
    sample += [r for r in ordered if _RARE.search(r.sequence) or "X" in r.sequence][:4]
    return {r.accession: r.sequence for r in sample}


def compatibility_verdict(result: dict[str, Any]) -> str:
    """Manifest string: ``verified: <fingerprint> ...`` only if every sampled protein
    agrees with its published vector at cosine >= COMPAT_MIN_COSINE."""
    min_cos, mean_cos = float(result["min_cosine"]), float(result["mean_cosine"])
    status = "verified" if min_cos >= COMPAT_MIN_COSINE else "failed"
    return (
        f"{status}: {FINGERPRINT} n={result['n']} min_cos={min_cos:.4f} "
        f"mean_cos={mean_cos:.4f} threshold={COMPAT_MIN_COSINE}"
    )


def main(argv: list[str] | None = None) -> None:
    from protloom.data.preparation import SOURCE_FILES, H5Embeddings, iter_fasta

    parser = argparse.ArgumentParser(prog="protloom.providers.prott5")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download")
    dl.add_argument("--dest", type=Path, required=True)
    compat = sub.add_parser("compat")
    compat.add_argument("--model-dir", type=Path, required=True)
    compat.add_argument("--sources", type=Path, required=True)
    compat.add_argument("--n", type=int, default=64)
    compat.add_argument("--max-length", type=int, default=4000)
    args = parser.parse_args(argv)
    if args.command == "download":
        print(download_model(args.dest))
        return
    records = list(iter_fasta(args.sources / SOURCE_FILES["fasta"]))
    sequences = compat_sample(records, args.n, args.max_length)
    published = H5Embeddings(args.sources / SOURCE_FILES["embeddings"]).load(sequences)
    result = compatibility_check(
        ProtT5Encoder(args.model_dir), sequences, published, args.max_length
    )
    print(json.dumps({**result, "verdict": compatibility_verdict(result)}, indent=2))


if __name__ == "__main__":
    main()
