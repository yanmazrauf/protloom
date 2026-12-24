"""Run one installed revision against the same external queries and snapshot."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.data.vectors import normalize_vectors
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.predictor import TabICLScorer
from protloom.ontology import Aspect
from research.baselines.methods import knn


def mean_score(*scores):
    values = [v for v in scores if v is not None]
    return sum(values) / len(values) if values else 0.0


def predict(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    folder = root / "snapshots/heldout"
    pool = json.loads((root / "pool.json").read_text())
    targets = json.loads((root / "holdout.json").read_text())["targets"]
    method = MethodConfig()
    hashes = {
        p.name: sha256_file(p)
        for p in [
            root / "holdout.json",
            root / "pool.json",
            root / "query.npz",
            folder / "manifest.json",
        ]
    }
    hashes["method"] = method.fingerprint()
    signature = output / "inputs.json"
    if signature.exists() and json.loads(signature.read_text()) != hashes:
        raise ValueError("Inputs changed. Use a clean results directory.")
    signature.write_text(json.dumps(hashes, indent=2))
    snap = Snapshot(folder, verify=True)
    try:
        scorer = TabICLScorer.from_config(Path("models"), method)
        engine = Engine(snap, method, scorer)
        with np.load(root / "query.npz") as vectors:
            for p, aspects in targets.items():
                for a in aspects:
                    path = output / f"{p}-{a}.json"
                    if path.exists():
                        continue
                    aspect = Aspect(a)
                    query = EngineQuery(
                        vector=normalize_vectors(vectors[p])[0],
                        sequence=pool["seq"][p],
                        known=[KnownTerm(t, 1.0) for t in pool["known"][p]],
                        accession=p,
                        taxon_id=pool["taxon"][p],
                        aspects=[aspect],
                        limit=None,
                    )
                    if engine.excluded_rows(query).size:
                        raise ValueError("Query present in reference")
                    start = time.perf_counter()
                    result = engine.predict(query).aspects[0]
                    elapsed = time.perf_counter() - start
                    row = {
                        "seconds": elapsed,
                        "protloom": {r.go_id: r.score for r in result.predictions},
                        "tabicl": {r.go_id: r.tabicl_score for r in result.predictions},
                        "transfer": {
                            r.go_id: mean_score(
                                r.neighbor_score, getattr(r, "annotation_score", None)
                            )
                            for r in result.predictions
                        },
                        "without_annotation": {
                            r.go_id: mean_score(r.tabicl_score, r.neighbor_score)
                            for r in result.predictions
                        },
                        "without_sequence": {
                            r.go_id: mean_score(
                                r.tabicl_score, getattr(r, "annotation_score", None)
                            )
                            for r in result.predictions
                        },
                        "knn": knn(engine, query, aspect),
                        "outcome": result.outcome.value,
                    }
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(row, allow_nan=False))
                    temp.replace(path)
                    print(p, a, result.outcome.value, round(elapsed, 2), flush=True)
    finally:
        snap.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/refresh"))
    parser.add_argument("--output", type=Path, default=Path("results/refresh/current"))
    args = parser.parse_args()
    predict(args.root, args.output)
