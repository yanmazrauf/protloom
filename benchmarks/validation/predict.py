"""Score held-out sequences without adding their vectors or labels to the reference."""

import json
from pathlib import Path

import numpy as np

from benchmarks.validation.cohort import OUT, ROOT, SNAPSHOT, settings
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.data.vectors import normalize_vectors
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.predictor import TabICLScorer
from protloom.ontology import Aspect
from research.baselines.methods import knn


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    pool = json.loads((ROOT / "pool.json").read_text())
    targets = json.loads((ROOT / "holdout.json").read_text())["targets"]
    method = settings()
    hashes = {
        p.name: sha256_file(p)
        for p in [
            ROOT / "holdout.json",
            ROOT / "pool.json",
            ROOT / "query.npz",
            SNAPSHOT / "manifest.json",
        ]
    }
    hashes["method"] = method.fingerprint()
    signature = OUT / "inputs.json"
    if signature.exists() and json.loads(signature.read_text()) != hashes:
        raise ValueError("Inputs changed. Use a clean results directory.")
    signature.write_text(json.dumps(hashes, indent=2))
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        scorer = TabICLScorer.from_config(Path("models"), method)
        engine = Engine(snap, method, scorer)
        with np.load(ROOT / "query.npz") as vectors:
            for p, aspects in targets.items():
                for a in aspects:
                    path = OUT / f"{p}-{a}.json"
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
                    result = engine.predict(query).aspects[0]
                    row = {
                        "protloom": {r.go_id: r.score for r in result.predictions},
                        "knn": knn(engine, query, aspect),
                        "outcome": result.outcome.value,
                    }
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(row, allow_nan=False))
                    temp.replace(path)
                    print(p, a, result.outcome.value, flush=True)
    finally:
        snap.close()


if __name__ == "__main__":
    predict()
