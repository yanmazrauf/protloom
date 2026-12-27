"""Train the fixed ProtT5 classifier once on the previous study's reference."""

import json
import time
from pathlib import Path

import numpy as np

from benchmarks.transfer.train import SNAPSHOT, design
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.ontology import Aspect

ROOT = Path("data/fusion")
DEST = Path(__file__).parent


def peak_mib():
    import psutil

    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        return info.peak_wset / 2**20
    import resource
    import sys

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def main():
    import torch

    from benchmarks.validation.mlp import train_model

    ROOT.mkdir(exist_ok=True, parents=True)
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        _, _, _, exclude = design(snap)
        meta = dict(
            snapshot=sha256_file(SNAPSHOT / "manifest.json"),
            reference=int((~exclude).sum()),
            threads=torch.get_num_threads(),
            seed=0,
        )
        for aspect in Aspect:
            selected = np.flatnonzero(snap.aspect_annotated[aspect] & ~exclude)
            labels = snap.labels.propagated[selected]
            cols = np.flatnonzero(
                (snap.term_aspect == aspect) & (np.asarray(labels.sum(axis=0)).ravel() > 0)
            )
            x = snap.vectors.vectors(selected)
            y = labels[:, cols]
            print(aspect, x.shape, y.shape, flush=True)
            start = time.perf_counter()
            cpu = time.process_time()
            net, mu, sd = train_model(x, y, seed=0)
            elapsed = time.perf_counter() - start
            seconds = time.process_time() - cpu
            path = ROOT / f"{aspect.value}.npz"
            np.savez(
                path,
                mean=mu.numpy(),
                sd=sd.numpy(),
                terms=snap.term_ids[cols],
                **{k: v.numpy() for k, v in net.state_dict().items()},
            )
            meta[aspect.value] = dict(
                proteins=len(x),
                outputs=len(cols),
                wall_s=elapsed,
                cpu_s=seconds,
                bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
            print(meta[aspect.value], flush=True)
            del net, x, y
        meta["peak_mib"] = peak_mib()
        (ROOT / "training.json").write_text(json.dumps(meta, indent=2))
    finally:
        snap.close()


if __name__ == "__main__":
    main()
