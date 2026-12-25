"""Paired evaluation by initial annotation status, with protein-level resampling."""

import csv
import json
from collections import defaultdict

import numpy as np

from benchmarks.ablation.cohort import (
    ARCHIVE,
    CAFA,
    CATEGORIES,
    DEST,
    ROOT,
    SNAPSHOT,
    previous_targets,
)
from benchmarks.ablation.predict import BASELINE, OUT
from benchmarks.metrics import DRAWS, average_precision, curves, fmax
from protloom.config import MethodConfig
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology

METHODS = ("tabicl", "transfer")
RANKINGS = (*METHODS, "knn")


def select(delta_fmax, delta_map):
    """Gains from including TabICL, averaged equally across GO aspects."""
    return "tabicl" if delta_map >= 0.01 or delta_fmax > 0.02 else "transfer"


def draws(cases):
    """Keep all aspects of a protein together, stratified by organism."""
    organisms = defaultdict(set)
    for c in cases:
        organisms[c["organism"]].add(c["accession"])
    rng = np.random.default_rng(0)
    weights = {}
    for organism in sorted(organisms):
        ids = sorted(organisms[organism])
        n = len(ids)
        x = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        weights.update(zip(ids, x.T, strict=True))
    return weights


def matrix(cases, graph, terms):
    columns = {t: i for i, t in enumerate(terms)}
    truth = np.zeros((len(cases), len(terms)), dtype=bool)
    for i, c in enumerate(cases):
        truth[i, [columns[t] for t in c["truth"]]] = True
    for method in RANKINGS:
        scores = np.zeros(truth.shape)
        for i, c in enumerate(cases):
            folder = "transfer" if method == "knn" else method
            path = OUT / folder / f"{c['accession']}-{c['aspect']}.json"
            run = json.loads(path.read_text())
            for t, value in run["knn" if method == "knn" else "scores"].items():
                if not 0 <= value <= 1:
                    raise ValueError("Invalid score")
                for parent in graph.ancestors(t) | {t}:
                    if parent in columns:
                        j = columns[parent]
                        scores[i, j] = max(scores[i, j], value)
            known = [columns[t] for t in graph.closure(c["known"]) if t in columns]
            if truth[i, known].any():
                raise ValueError("Known positive")
            scores[i, known] = 0
            if method == "knn":
                continue
            c[method + "_s"] = run["seconds"]
            c[method + "_cpu_s"] = run["cpu"]
            c[method + "_outcome"] = run["outcome"]
        yield method, scores, truth


def evaluate(cases, graph, toi, weights):
    result = []
    for a in Aspect:
        group = [c for c in cases if c["aspect"] == a.value]
        terms = sorted(t for t in toi if graph.aspect(t) == a)
        w = np.column_stack([weights[c["accession"]] for c in group])
        w = np.vstack([np.ones(len(group)), w])
        points = []
        for method, scores, truth in matrix(group, graph, terms):
            values = curves(scores, truth)
            ap = np.array([average_precision(s, t) for s, t in zip(scores, truth, strict=True)])
            for c, v in zip(group, ap, strict=True):
                c[method + "_ap"] = v
            f = np.concatenate([fmax(values, batch) for batch in np.array_split(w, 25)])
            points.append(np.stack([f, w @ ap / w.sum(axis=1)]))
        result.append(np.stack(points))
    return np.array(result)


def write(name, rows):
    with (DEST / name).open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def main():
    cases = json.loads((ROOT / "cases.json").read_text())
    targets = {c["accession"] for c in cases}
    selection = {c["accession"] for c in cases if c["split"] == "selection"}
    test = {c["accession"] for c in cases if c["split"] == "test"}
    if selection & test or targets & previous_targets():
        raise ValueError("Target overlap")
    with (ROOT / "hits.tsv").open() as rows:
        for row in rows:
            p, q, *_ = row.split()
            if p in targets and p != q and (q in targets or q.startswith("prior")):
                raise ValueError("Alignment overlap")
    setup = {}
    for method in METHODS:
        inputs = json.loads((OUT / method / "inputs.json").read_text())
        if inputs["cases"] != sha256_file(ROOT / "cases.json") or inputs[
            "reference"
        ] != sha256_file(SNAPSHOT / "manifest.json"):
            raise ValueError("Changed queries or reference")
        if inputs["method"] != method or inputs["config"] != BASELINE:
            raise ValueError("Wrong comparator")
        setup[method] = json.loads((OUT / method / "setup.json").read_text())["seconds"]
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = (set((CAFA / "toi_2025_03.tsv").read_text().split()) & graph.terms.keys()) - ROOTS
    results = []
    rule = {}
    for split in ("selection", "test"):
        subset = [c for c in cases if c["split"] == split]
        weights = draws(subset)
        for category in CATEGORIES:
            group = [c for c in subset if c["category"] == category]
            scores = evaluate(group, graph, toi, weights)
            macro = scores.mean(0)
            if split == "selection":
                rule[category] = select(*(macro[0, :, 0] - macro[1, :, 0]))
            for a, pair in zip([a.value for a in Aspect] + ["mean"], [*scores, macro], strict=True):
                rows = [r for r in group if a == "mean" or r["aspect"] == a]
                row = dict(
                    split=split, category=category, aspect=a, n=len(rows), selected=rule[category]
                )
                for method, values in zip(RANKINGS, pair, strict=True):
                    row[method + "_fmax"], row[method + "_map"] = values[:, 0]
                    if method == "knn":
                        continue
                    row[method + "_median_s"] = np.median([c[method + "_s"] for c in rows])
                tail = 0.05 / 12 if split == "test" and a == "mean" else 0.025
                for metric, diff in zip(("fmax", "map"), pair[0] - pair[1], strict=True):
                    row[metric + "_delta"] = diff[0]
                    row[metric + "_low"], row[metric + "_high"] = np.quantile(
                        diff[1:], [tail, 1 - tail]
                    )
                results.append(row)
            print(split, category, rule[category], macro[:, :, 0].round(4), flush=True)
    for c in cases:
        c["positives"] = len(c.pop("truth"))
        c["visible"] = len(c.pop("known"))
    write("targets.csv", cases)
    write("scores.csv", results)
    sources = [
        ARCHIVE,
        CAFA / "toi_2025_03.tsv",
        ROOT / "cases.json",
        ROOT / "hits.tsv",
        SNAPSHOT / "go-basic.obo",
    ]
    manifest = dict(
        baseline=BASELINE,
        transfer=MethodConfig().transfer_fingerprint(),
        selected=rule,
        selection=len(selection),
        test=len(test),
        previous=len(previous_targets()),
        draws=DRAWS,
        setup_seconds=setup,
        sha256={p.as_posix(): sha256_file(p) for p in sources},
    )
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
