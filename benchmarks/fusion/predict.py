"""Run the two components on identical precomputed vectors and GO vocabularies."""

import argparse
import json
import time

import numpy as np
from scipy.special import expit

from benchmarks.fusion.select import blend
from benchmarks.fusion.train import DEST, ROOT, SNAPSHOT, peak_mib
from benchmarks.transfer.train import design
from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.engine.knowledge import visible_from_terms
from protloom.engine.request import RequestState
from protloom.ontology import Aspect, Ontology


def forward(model, vector):
    x = (vector - model["mean"]) / model["sd"]
    h = model["0.weight"] @ x + model["0.bias"]
    h = (h - h.mean()) / np.sqrt(h.var() + 1e-5)
    h = np.maximum(0, h * model["1.weight"] + model["1.bias"])
    return expit(model["4.weight"] @ h + model["4.bias"])


class Predictor:
    def __init__(self, method):
        self.mode = method
        self.cfg = MethodConfig()
        selected = json.loads((DEST / "selection.json").read_text())
        self.weight = selected["weight"]
        self.snap = None
        if method != "mlp":
            self.snap = Snapshot(SNAPSHOT)
            _, _, _, exclude = design(self.snap)
            self.blocked = np.flatnonzero(exclude)
            self.graph = self.snap.ontology
            if (~exclude).sum() != selected["reference"] or self.snap.taxonomy.available:
                raise ValueError("Unexpected reference")
        else:
            self.graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
        self.models = {}
        self.cols = {}
        self.edges = {}
        for a in Aspect:
            with np.load(ROOT / f"{a.value}.npz") as f:
                cols = {str(t): j for j, t in enumerate(f["terms"])}
                self.cols[a] = cols
                if method != "protloom":
                    self.models[a] = {k: f[k] for k in f.files if k != "terms"}
                    edges = [
                        (j, cols[parent])
                        for t, j in cols.items()
                        for parent in self.graph.ancestors(t)
                        if parent in cols
                    ]
                    self.edges[a] = np.asarray(edges).T

    def scores(self, c, vector):
        a = Aspect(c["aspect"])
        cols = self.cols[a]
        knowledge = visible_from_terms(self.graph, c["known"])
        if knowledge.category(a).value != c["category"]:
            raise ValueError("Query state mismatch")
        known = [cols[t] for t in knowledge.closure[a] if t in cols]
        result = {}
        if self.snap is not None:
            state = RequestState(self.snap, self.cfg, vector, np.empty(0), self.blocked, knowledge)
            seq, ann, _ = state.transfer(a)
            n = int(bool(seq)) + int(bool(ann))
            t = np.zeros(len(cols), dtype=np.float32)
            for term in seq.keys() | ann.keys():
                t[cols[term]] = round((seq.get(term, 0) + ann.get(term, 0)) / n, 6)
            t[known] = 0
            result["protloom"] = t
        if self.mode != "protloom":
            m = forward(self.models[a], vector)
            children, parents = self.edges[a]
            np.maximum.at(m, parents, m[children])
            m[known] = 0
            result["mlp"] = m
        if self.mode == "fusion":
            result["fusion"] = blend(result["protloom"], result["mlp"], self.weight)
        return result

    def close(self):
        if self.snap is not None:
            self.snap.close()


def inputs():
    cases = json.loads((ROOT / "cases.json").read_text())
    with np.load(ROOT / "vectors.npz") as data:
        vectors = dict(zip(data["ids"], data["x"], strict=True))
    return cases, vectors


def check():
    training = json.loads((ROOT / "training.json").read_text())
    selection = json.loads((DEST / "selection.json").read_text())
    if (
        training["snapshot"] != sha256_file(SNAPSHOT / "manifest.json")
        or selection["method"] != MethodConfig().transfer_fingerprint()
        or training["reference"] != selection["reference"]
    ):
        raise ValueError("Inputs changed")
    for a in Aspect:
        if training[a.value]["sha256"] != sha256_file(ROOT / f"{a.value}.npz"):
            raise ValueError("Weights changed")


def predict():
    check()
    cases, vectors = inputs()
    model = Predictor("both")
    try:
        for a in Aspect:
            group = [c for c in cases if c["aspect"] == a.value]
            shape = (len(group), len(model.cols[a]))
            out = {
                m: np.lib.format.open_memmap(
                    ROOT / f"{a.value}-{m}.npy", mode="w+", dtype="f", shape=shape
                )
                for m in ("protloom", "mlp")
            }
            for i, c in enumerate(group):
                scores = model.scores(c, vectors[c["accession"]])
                for m, arr in out.items():
                    arr[i] = scores[m]
                if i % 500 == 0:
                    print(a, i, len(group), flush=True)
            for arr in out.values():
                arr.flush()
    finally:
        model.close()


def profile(method):
    check()
    cases, vectors = inputs()
    sample = []
    for category in ("NK", "LK", "PK"):
        for a in Aspect:
            sample.extend(
                [c for c in cases if c["category"] == category and c["aspect"] == a.value][:20]
            )
    np.random.default_rng(0).shuffle(sample)
    start = time.perf_counter()
    model = Predictor(method)
    setup = time.perf_counter() - start
    try:

        def run(c):
            start = time.perf_counter()
            scores = model.scores(c, vectors[c["accession"]])[method]
            np.argsort(-scores, kind="stable")[:20]
            return 1000 * (time.perf_counter() - start)

        first = run(sample[0])
        for c in sample:
            run(c)
        cpu = time.process_time()
        times = [run(c) for _ in range(3) for c in sample]
        cpu_ms = 1000 * (time.process_time() - cpu) / len(times)
        stats = dict(
            method=method,
            setup_s=setup,
            first_ms=first,
            calls=len(times),
            median_ms=float(np.median(times)),
            p95_ms=float(np.quantile(times, 0.95)),
            cpu_ms=cpu_ms,
            peak_mib=peak_mib(),
        )
        (ROOT / f"{method}.json").write_text(json.dumps(stats))
        print(stats, flush=True)
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["protloom", "mlp", "fusion"])
    args = parser.parse_args()
    if args.profile:
        profile(args.profile)
    else:
        predict()
