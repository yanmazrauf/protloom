"""Compare retrieval rules with a matched MLP on paired CAFA5 queries."""

import json
from collections import defaultdict

import numpy as np

from benchmarks.ablation.cohort import CAFA, SNAPSHOT
from benchmarks.ablation.report import draws
from benchmarks.comparison.report import matrices, write
from benchmarks.metrics import DRAWS, average_precision, curves, fmax
from benchmarks.transfer.cohort import DEST, ROOT, previous
from protloom.config import MethodConfig
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology

METHODS = ("previous", "sequence", "eligible", "protloom", "mlp")
OUTPUT = ROOT / "predictions"


def predictions(method, group):
    for c in group:
        path = OUTPUT / f"{c['accession']}-{c['aspect']}.json"
        yield json.loads(path.read_text())[method]


def summarize(split, task, aspect, estimates, n):
    ref = estimates["protloom"][1]
    for method, (f, ap, recall) in estimates.items():
        delta = ref - ap
        # Two reserve tasks and two comparators. Other intervals are descriptive.
        primary = split == "reserve" and aspect == "mean" and method in {"previous", "mlp"}
        tail = 0.025 / 4 if primary else 0.025
        low, high = np.quantile(delta[1:], [tail, 1 - tail])
        yield dict(
            split=split,
            category=task,
            aspect=aspect,
            method=method,
            queries=n,
            fmax=f[0],
            map=ap[0],
            candidate_recall=recall[0],
            map_delta=delta[0],
            confidence=1 - 2 * tail,
            low=low,
            high=high,
        )


def main():
    info = json.loads((OUTPUT / "inputs.json").read_text())
    if (
        info["method"] != MethodConfig().transfer_fingerprint()
        or info["cases"] != sha256_file(ROOT / "cases.json")
        or info["snapshot"] != sha256_file(SNAPSHOT / "manifest.json")
    ):
        raise ValueError("Prediction provenance mismatch")
    cases = previous() + json.loads((ROOT / "cases.json").read_text())
    ids = {c["accession"] for c in cases}
    with np.load(ROOT / "mlp.npz") as raw:
        if set(raw.files) != ids | {"terms"}:
            raise ValueError("Unexpected MLP targets")
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    results, targets = [], []
    for split in ("selection", "test", "reserve"):
        selected = [c for c in cases if c["split"] == split]
        weights = draws(selected)
        for task in sorted({c["category"] for c in selected}):
            pool = [c for c in selected if c["category"] == task]
            pooled = defaultdict(list)
            n = 0
            for a in Aspect:
                group = [c for c in pool if c["aspect"] == a.value]
                if not group:
                    continue
                records = [
                    dict(
                        split=split,
                        category=task,
                        aspect=a.value,
                        accession=c["accession"],
                        organism=c["organism"],
                        positives=len(c["truth"]),
                    )
                    for c in group
                ]
                w = np.column_stack([weights[c["accession"]] for c in group])
                w = np.vstack([np.ones(len(group)), w])
                # Two reserve MF queries cannot support a bootstrap comparison.
                tiny = split == "reserve" and a == Aspect.MF
                if tiny:
                    w = w[:1]
                support = {}
                estimates = {}
                for method, x, y in matrices(
                    group, graph, a, toi, methods=METHODS, source=predictions, root=ROOT
                ):
                    if method in ("previous", "protloom"):
                        support[method] = x > 0
                    if method == "mlp":
                        for name, mask in support.items():
                            for rec, s, t, keep in zip(records, x, y, mask, strict=True):
                                rec["mlp_on_" + name] = average_precision(np.where(keep, s, 0), t)
                    ap = np.asarray([average_precision(s, t) for s, t in zip(x, y, strict=True)])
                    recall = ((x > 0) & y).sum(1) / y.sum(1)
                    for record, score, hit in zip(records, ap, recall, strict=True):
                        record[method] = score
                        record[method + "_recall"] = hit
                    if tiny:
                        continue
                    values = curves(x, y)
                    f = np.concatenate([fmax(values, b) for b in np.array_split(w, 25)])
                    estimates[method] = np.stack([f, w @ ap / w.sum(1), w @ recall / w.sum(1)])
                    pooled[method].append(estimates[method])
                targets.extend(records)
                if not tiny:
                    n += len(group)
                    results.extend(summarize(split, task, a.value, estimates, len(group)))
            means = {m: np.mean(v, axis=0) for m, v in pooled.items()}
            results.extend(summarize(split, task, "mean", means, n))
            print(split, task, n, flush=True)
    write("scores.csv", results, DEST)
    write("targets.csv", targets, DEST)
    info.update(
        proteins=len(ids),
        queries=len(cases),
        draws=DRAWS,
        mlp=sha256_file(ROOT / "mlp.npz"),
        training=json.loads((ROOT / "training.json").read_text()),
    )
    (DEST / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
