"""Paired, species-stratified evaluation of evidence-preserving MLP reranking."""

import json
from collections import defaultdict

import numpy as np

from benchmarks.ablation.cohort import CAFA, CATEGORIES
from benchmarks.ablation.report import draws
from benchmarks.comparison.report import write
from benchmarks.fusion.predict import check
from benchmarks.fusion.select import blend
from benchmarks.fusion.train import DEST, ROOT
from benchmarks.metrics import DRAWS, average_precision, curves, fmax
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect

METHODS = ("protloom", "mlp", "fusion", "masked_mlp", "unrestricted")


def arrays(group, terms, toi):
    keep = np.array([i for i, t in enumerate(terms) if t in toi])
    cols = {terms[i]: j for j, i in enumerate(keep)}
    missing = [sum(t not in cols for t in c["truth"]) for c in group]
    # Give positives outside the training vocabulary zero score, retaining the recall denominator.
    truth = np.zeros((len(group), len(keep) + max(missing)), dtype=bool)
    for j, c in enumerate(group):
        if not set(c["truth"]) <= toi:
            raise ValueError("Unexpected truth term")
        truth[j, [cols[t] for t in c["truth"] if t in cols]] = True
        truth[j, len(keep) : len(keep) + missing[j]] = True
    return keep, truth


def predictions(a, indices, keep, width, weight):
    def load(method):
        values = np.load(ROOT / f"{a.value}-{method}.npy", mmap_mode="r")
        scores = np.zeros((len(indices), width), dtype=np.float32)
        scores[:, : len(keep)] = values[np.ix_(indices, keep)]
        if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
            raise ValueError("Invalid component scores")
        return scores

    transfer = load("protloom")
    neural = load("mlp")
    yield "protloom", transfer
    yield "mlp", neural
    yield "fusion", blend(transfer, neural, weight)
    yield "masked_mlp", blend(transfer, neural, 1.0)
    yield "unrestricted", blend(transfer, neural, weight, restrict=False)


def top20(scores, truth, order):
    """Fixed 20 slots. Break ties by GO ID and leave unanswered slots empty."""
    positive = order[scores[order] > 0]
    chosen = positive[np.argsort(-scores[positive], kind="stable")[:20]]
    return int(truth[chosen].sum())


def summarize(task, aspect, values, n):
    for method, (f, ap, recall, p20, r20) in values.items():
        delta = values["fusion"][1] - ap
        primary = task == "all" and method in ("protloom", "mlp")
        tail = 0.0125 if primary else 0.025
        low, high = np.quantile(delta[1:], [tail, 1 - tail])
        yield dict(
            category=task,
            aspect=aspect,
            method=method,
            queries=n,
            fmax=f,
            map=ap[0],
            candidate_recall=recall,
            precision20=p20,
            recall20=r20,
            delta=delta[0],
            confidence=1 - 2 * tail,
            low=low,
            high=high,
        )


def aggregate(pool):
    return {
        m: (
            np.mean([v[0] for v in rows]),
            np.mean([v[1] for v in rows], axis=0),
            np.mean([v[2] for v in rows]),
            np.mean([v[3] for v in rows]),
            np.mean([v[4] for v in rows]),
        )
        for m, rows in pool.items()
    }


def main():
    check()
    choice = json.loads((DEST / "selection.json").read_text())
    cases = json.loads((ROOT / "cases.json").read_text())
    weights = draws(cases)
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    results, targets = [], []
    overall = defaultdict(list)
    for task in CATEGORIES:
        totals = defaultdict(list)
        n = 0
        for a in Aspect:
            aspect = [c for c in cases if c["aspect"] == a.value]
            idx = [j for j, c in enumerate(aspect) if c["category"] == task]
            group = [aspect[j] for j in idx]
            n += len(idx)
            with np.load(ROOT / f"{a.value}.npz") as f:
                keep, y = arrays(group, f["terms"], toi)
                order = np.argsort(f["terms"][keep])
            records = [
                dict(
                    accession=c["accession"],
                    organism=c["organism"],
                    category=task,
                    aspect=a.value,
                    positives=len(c["truth"]),
                )
                for c in group
            ]
            w = np.column_stack([weights[c["accession"]] for c in group])
            den = w.sum(1)
            estimates = {}
            for m, x in predictions(a, idx, keep, y.shape[1], choice["weight"]):
                ap = np.array([average_precision(s, t) for s, t in zip(x, y, strict=True)])
                for rec, v in zip(records, ap, strict=True):
                    rec[m] = v
                f = fmax(curves(x, y), np.ones((1, len(group))))[0]
                recall = np.mean(((x > 0) & y).sum(1) / y.sum(1))
                hits = np.array([top20(s, t, order) for s, t in zip(x, y, strict=True)])
                estimates[m] = (
                    f,
                    np.r_[ap.mean(), (w @ ap) / den],
                    recall,
                    hits.mean() / 20,
                    np.mean(hits / y.sum(1)),
                )
                totals[m].append(estimates[m])
            targets.extend(records)
            results.extend(summarize(task, a.value, estimates, len(idx)))
            print(task, a, len(group), flush=True)
        means = aggregate(totals)
        results.extend(summarize(task, "mean", means, n))
        for m, value in means.items():
            overall[m].append(value)
    results.extend(summarize("all", "mean", aggregate(overall), len(cases)))
    write("scores.csv", results, DEST)
    write("targets.csv", targets, DEST)
    write("cost.csv", [json.loads((ROOT / f"{m}.json").read_text()) for m in METHODS[:3]], DEST)
    meta = dict(
        method=choice["method"],
        weight=choice["weight"],
        proteins=len(weights),
        queries=len(cases),
        positives=sum(len(c["truth"]) for c in cases),
        draws=DRAWS,
        training=json.loads((ROOT / "training.json").read_text()),
        cases=sha256_file(ROOT / "cases.json"),
        vectors=sha256_file(ROOT / "vectors.npz"),
    )
    (DEST / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
