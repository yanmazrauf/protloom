"""Evaluate novel terms and measure paired differences without retuning the models."""

import csv
import json
from collections import Counter

import numpy as np

from benchmarks.cohort import BASELINES, DEST, HOLDOUT, ROOT
from benchmarks.metrics import average_precision, curves, fmax, resample_weights
from benchmarks.predict import METHODS
from benchmarks.similarity import strata
from protloom.data.snapshots import sha256_file

COMPARISON = (*METHODS, "previous")
RESULTS = DEST / "results"


def ranking(scores, positives, mask):
    """Include every unreturned positive at score zero. Break top-k ties by GO ID."""
    terms = sorted((set(scores) | positives) - mask)
    values = np.array([scores.get(t, 0.0) for t in terms])
    truth = np.array([t in positives for t in terms], dtype=bool)
    if truth.sum() != len(positives) or not truth.any():
        raise ValueError("Missing or previously known positive")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1.00001:
        raise ValueError("Invalid prediction score")
    top = np.argsort(-values, kind="stable")[:20]
    hits = (truth[top] & (values[top] > 0)).sum()
    return (
        average_precision(values, truth),
        hits / truth.sum(),
        float(values.max() > 0),
        curves(values[None], truth[None])[:, 0],
    )


def write(name, rows):
    with (RESULTS / name).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def groups(cases):
    main = np.array([c["species"] in BASELINES for c in cases])
    yield "GOA", main
    for field in ("category", "aspect", "species"):
        for value in sorted({c[field] for c in cases if c["species"] in BASELINES}):
            yield value, main & [c[field] == value for c in cases]
    yield "PMID_only", main & [all(e[2].startswith("PMID:") for e in c["evidence"]) for c in cases]
    yield "no_snapshot_labels", main & [c["visible"] == "NK" for c in cases]
    yield "same_aspect", main & [c["visible"] == "PK" for c in cases]
    yield "unknown_aspect", main & [c["visible"] != "PK" for c in cases]
    yield "PomBase", np.array([c["species"] == "pombe" for c in cases])
    yield "GOEX", np.array([c["species"] in HOLDOUT for c in cases])
    for label in sorted({c["similarity"] for c in cases if c["species"] in BASELINES}):
        yield label, main & [c["similarity"] == label for c in cases]
    for aspect in sorted({c["aspect"] for c in cases if c["similarity"] == "remote"}):
        subset = main & [c["similarity"] == "remote" and c["aspect"] == aspect for c in cases]
        if subset.any():
            yield "remote_" + aspect, subset


def main():
    info = json.loads((DEST / "sources.json").read_text())
    if sha256_file(ROOT / "cases.json") != info["cases_sha256"]:
        raise ValueError("Unexpected cohort")
    cases = json.loads((ROOT / "cases.json").read_text())
    RESULTS.mkdir(exist_ok=True)
    keys = [c["accession"] + c["aspect"] for c in cases]
    ids = np.array([c["accession"] for c in cases])
    aspects = np.array([c["aspect"] for c in cases])
    with (ROOT / "identity.tsv").open() as lines:
        similarity = strata(ids, lines)
    records = []
    for c in cases:
        label, identity = similarity[c["accession"]]
        c["similarity"] = label
        records.append(
            dict(
                accession=c["accession"],
                species=c["species"],
                aspect=c["aspect"],
                knowledge=c["category"],
                similarity=label,
                identity=identity,
                snapshot_knowledge=c["visible"],
                new_terms=len(c["truth"]),
                targets="|".join(c["truth"]),
                prior_terms="|".join(c["mask"]),
                first_date=min(e[1] for e in c["evidence"]),
                evidence="|".join(":".join(e) for e in c["evidence"]),
            )
        )
    metrics = {}
    cost = []
    for method in COMPARISON:
        data = json.loads((ROOT / f"{method}.json").read_text())
        if set(data["scores"]) != set(keys) or data["cohort"] != info["cases_sha256"]:
            raise ValueError("Unmatched predictions")
        measurements = []
        for c, k, r in zip(cases, keys, records, strict=True):
            scores = data["scores"][k]
            if method in {"previous", "protloom"}:
                head = data["heads"][c["accession"]][c["aspect"]]
                if head != (None if c["visible"] == "PK" else c["aspect"] + "-full"):
                    raise ValueError("Unexpected model routing")
            if method == "protloom":
                r["head"] = head or "transfer"
                r["supported_targets"] = len(scores.keys() & set(c["truth"]))
                top = sorted(scores, key=lambda t: (-scores[t], t))[:20]
                r["service_r20"] = round(len(set(top) & set(c["truth"])) / len(c["truth"]), 7)
            result = ranking(scores, set(c["truth"]), set(c["mask"]))
            measurements.append(result)
            r[method + "_ap"] = round(result[0], 7)
            r[method + "_r20"] = round(result[1], 7)
        metrics[method] = tuple(np.asarray(v) for v in zip(*measurements, strict=True))
        seconds = data["seconds"]
        cost.append(
            dict(
                method=method,
                proteins=len(set(ids)),
                queries=len(keys),
                seconds=round(seconds, 4),
                ms_per_protein=round(1000 * seconds / len(set(ids)), 3),
            )
        )
        del data
    summary = []
    for name, mask in groups(cases):
        count = int(mask.sum())
        proteins = len(set(ids[mask]))
        primary = name in {"GOA", "same_aspect", "unknown_aspect", "remote", "close"}
        if primary:
            weights = resample_weights(ids[mask])
        for method, (ap, recall, coverage, pr) in metrics.items():
            # Optimize the threshold within each aspect, then average across aspects.
            fs = []
            for a in sorted(set(aspects[mask])):
                v = pr[mask & (aspects == a)]
                fs.append(fmax(v.transpose(1, 0, 2), np.ones((1, len(v))))[0])
            diff = metrics["protloom"][0][mask] - ap[mask]
            lo = hi = ""
            if primary and method != "protloom":
                alpha = 0.05 / (len(COMPARISON) - 1)
                paired = (weights @ diff) / weights.sum(1)
                lo, hi = np.round(np.quantile(paired, [alpha / 2, 1 - alpha / 2]), 6)
            summary.append(
                dict(
                    group=name,
                    method=method,
                    proteins=proteins,
                    queries=count,
                    terms=sum(c["new_terms"] for c, m in zip(records, mask, strict=True) if m),
                    map=round(ap[mask].mean(), 6),
                    fmax=round(float(np.mean(fs)), 6),
                    recall20=round(recall[mask].mean(), 6),
                    coverage=round(coverage[mask].mean(), 6),
                    delta_map=round(diff.mean(), 6),
                    lower=lo,
                    upper=hi,
                )
            )
    write("queries.csv", records)
    write("scores.csv", summary)
    write("runtime.csv", cost)
    print(Counter(r["knowledge"] for r in records))


if __name__ == "__main__":
    main()
