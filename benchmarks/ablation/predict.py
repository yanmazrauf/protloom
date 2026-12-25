"""Time complete predictions, using a fresh process for each method."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from benchmarks.ablation.cohort import ROOT, SNAPSHOT
from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.predictor import TabICLScorer
from protloom.ontology import Aspect

OUT = Path("results/ablation")
BASELINE = "c3339f81af7dbe73"


def predict(method):
    cfg = MethodConfig()
    cases = json.loads((ROOT / "cases.json").read_text())
    folder = OUT / method
    folder.mkdir(parents=True, exist_ok=True)
    if method == "tabicl" and cfg.fingerprint() != BASELINE:
        raise ValueError("Use the archived 1efa384 implementation")
    inputs = {
        "cases": sha256_file(ROOT / "cases.json"),
        "reference": sha256_file(SNAPSHOT / "manifest.json"),
        "config": cfg.fingerprint(),
        "method": method,
    }
    signature = folder / "inputs.json"
    if signature.exists() and json.loads(signature.read_text()) != inputs:
        raise ValueError("Inputs changed")
    signature.write_text(json.dumps(inputs, indent=2))
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        start = time.perf_counter()
        scorer = TabICLScorer.from_config(Path("models"), cfg) if method == "tabicl" else None
        engine = Engine(snap, cfg, scorer)
        setup = folder / "setup.json"
        if not setup.exists():
            setup.write_text(json.dumps({"seconds": time.perf_counter() - start}))
        for i, case in enumerate(cases):
            p, a = case["accession"], case["aspect"]
            path = folder / f"{p}-{a}.json"
            if path.exists():
                continue
            record = snap.store.protein_by_identifier(p)
            row = record.vector_row
            q = EngineQuery(
                vector=snap.vectors.vectors(np.array([row]))[0],
                sequence=snap.store.sequence(record.protein_id),
                accession=p,
                taxon_id=record.organism_id,
                known=[KnownTerm(t, 1.0) for t in case["known"]],
                aspects=[Aspect(a)],
                limit=None,
            )
            if row not in engine.excluded_rows(q):
                raise ValueError("Missing query exclusion")
            start = time.perf_counter()
            cpu = time.process_time()
            result = engine.predict(q).aspects[0]
            elapsed = time.perf_counter() - start
            cpu = time.process_time() - cpu
            if method == "transfer" and (
                result.context
                or "tabicl" in sys.modules
                or any(r.tabicl_score is not None for r in result.predictions)
            ):
                raise ValueError("Unexpected tabular inference")
            data = dict(
                seconds=elapsed,
                cpu=cpu,
                outcome=result.outcome.value,
                scores={r.go_id: r.score for r in result.predictions},
            )
            if method == "transfer":
                data["knn"] = engine.request_state(q).neighbor_scores(Aspect(a), 10)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, allow_nan=False))
            temp.replace(path)
            if i % 50 == 0:
                print(i, case["category"], a, elapsed, len(data["scores"]), flush=True)
    finally:
        snap.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["tabicl", "transfer"])
    predict(parser.parse_args().method)
