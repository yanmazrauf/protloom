"""Score every method on identical protein–aspect pairs and frozen GO terms."""

import csv
import json
from collections import defaultdict

import numpy as np

from benchmarks.ablation.cohort import CAFA, CATEGORIES
from benchmarks.ablation.cohort import ROOT as COHORT
from benchmarks.ablation.report import draws
from benchmarks.cafa5.score import EXTERNAL
from benchmarks.comparison.external import ARCHIVES
from benchmarks.comparison.predict import DEST, ROOT, SNAPSHOT, test_cases
from benchmarks.metrics import DRAWS, average_precision, curves, fmax
from benchmarks.plot import effect_plot
from benchmarks.validation.report import neural
from protloom.config import MethodConfig
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError

LOCAL = ("protloom", "sequence", "knn", "nearest")
NETWORKS = ("mlp", "proteinfer", "mlp1", "mlp2")
METHODS = (*LOCAL, *NETWORKS, *ARCHIVES, *EXTERNAL.values())


def sparse_predictions(method, group):
    if method in LOCAL:
        for c in group:
            path = ROOT / "local" / f"{c['accession']}-{c['aspect']}.json"
            yield json.loads(path.read_text())[method]
        return
    if method in ARCHIVES:
        rows = json.loads((ROOT / f"{method}.json").read_text())
    else:
        rows = defaultdict(dict)
        with (ROOT / f"{method}.tsv").open() as handle:
            for line in handle:
                p, term, value = line.split()
                rows[p][term] = max(float(value), rows[p].get(term, 0))
    for c in group:
        yield rows.get(c["accession"], {})


def normalize(scores, graph, cols, known, keep):
    """Max-propagate before removing known terms and restricting to terms of interest."""
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError("Scores must be finite and between zero and one")
    for term in sorted(cols, key=lambda t: len(graph.ancestors(t)), reverse=True):
        for parent in graph.parents(term):
            if parent in cols:
                dest = scores[:, cols[parent]]
                np.maximum(dest, scores[:, cols[term]], out=dest)
    for row, indices in enumerate(known):
        scores[row, indices] = 0
    return scores[:, keep]


def matrices(group, graph, aspect, toi, *, methods=METHODS, source=sparse_predictions, root=ROOT):
    terms = sorted(
        t
        for t, info in graph.terms.items()
        if not info.obsolete and t not in ROOTS and graph.aspect(t) == aspect
    )
    cols = {t: i for i, t in enumerate(terms)}
    keep = [cols[t] for t in terms if t in toi]
    ground = np.zeros((len(group), len(cols)), dtype=bool)
    known = []
    for i, c in enumerate(group):
        ground[i, [cols[t] for t in c["truth"]]] = True
        known.append([cols[t] for t in graph.closure(c["known"]) if t in cols])
        if ground[i, known[-1]].any() or not set(c["truth"]) <= toi:
            raise ValueError("Invalid held-out terms")
    ids = [c["accession"] for c in group]
    for method in methods:
        if method in NETWORKS:
            scores = neural(root / f"{method}.npz", ids, graph, cols)
        else:
            scores = np.zeros(ground.shape)
            for i, pred in enumerate(source(method, group)):
                for t, value in pred.items():
                    try:
                        term = graph.canonical(t)
                    except OntologyError:
                        continue
                    j = cols.get(term)
                    if j is not None:
                        scores[i, j] = max(scores[i, j], value)
        yield method, normalize(scores, graph, cols, known, keep), ground[:, keep]


def write(name, rows, dest=DEST):
    with (dest / name).open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: round(float(v), 6) if isinstance(v, (np.floating, float)) else v
                    for k, v in row.items()
                }
            )


def summarize(category, aspect, method, estimates, base, n, covered):
    row = dict(category=category, aspect=aspect, method=method, queries=n, covered=covered)
    for metric, x, ref in zip(("fmax", "map"), estimates, base, strict=True):
        row[metric] = x[0]
        diff = ref - x
        row[metric + "_delta"] = diff[0]
        row[metric + "_low"], row[metric + "_high"] = np.quantile(diff[1:], [0.025, 0.975])
    # Three comparisons per group plus the annotation ablation for LK and PK.
    primary = method in {"knn", "mlp", "proteinfer"} or (method == "sequence" and category != "NK")
    bounds = ["", ""]
    if primary and aspect == "mean":
        tail = 0.05 / (2 * 11)
        bounds = np.quantile((base[1] - estimates[1])[1:], [tail, 1 - tail])
    row["adjusted_map_low"], row["adjusted_map_high"] = bounds
    return row


def plot_effects(results):
    labels = {"mlp": "MLP", "sequence": "Sequence"}
    rows = [
        (
            f"{r['category']} / {labels[r['method']]}",
            r["map_delta"],
            r["adjusted_map_low"],
            r["adjusted_map_high"],
        )
        for r in results
        if r["method"] in labels and r["adjusted_map_low"] != ""
    ]
    effect_plot(
        DEST / "effects.svg",
        rows,
        "control",
        "ProtLoom",
        confidence="99.55%",
        row_label="Task / control",
    )


def main():
    cases = test_cases()
    inputs = json.loads((ROOT / "inputs.json").read_text())
    if (
        inputs["snapshot"] != sha256_file(SNAPSHOT / "manifest.json")
        or inputs["targets"] != sha256_file(ROOT / "targets.fa")
        or inputs["cases"] != sha256_file(COHORT / "cases.json")
    ):
        raise ValueError("Source mismatch")
    ids = {c["accession"] for c in cases}
    for method in NETWORKS:
        with np.load(ROOT / f"{method}.npz") as raw:
            if set(raw.files) != ids | {"terms"}:
                raise ValueError(f"Unexpected {method} target set")
    for method, digest in ARCHIVES.items():
        if sha256_file(ROOT / f"{method}.download") != digest:
            raise ValueError(f"Unexpected {method} source")
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    weights = draws(cases)
    results, shared, targets = [], [], []
    for category in CATEGORIES:
        totals = defaultdict(list)
        counts = defaultdict(int)
        subset = [c for c in cases if c["category"] == category]
        for a in Aspect:
            group = [c for c in subset if c["aspect"] == a.value]
            w = np.column_stack([weights[c["accession"]] for c in group])
            w = np.vstack([np.ones(len(group)), w])
            individual = [
                dict(
                    accession=c["accession"],
                    organism=c["organism"],
                    category=category,
                    aspect=a.value,
                    positives=len(c["truth"]),
                )
                for c in group
            ]
            for method, scores, truth in matrices(group, graph, a, toi):
                ap = np.array([average_precision(x, t) for x, t in zip(scores, truth, strict=True)])
                values = curves(scores, truth)
                covered = values[2, :, 0] > 0
                for rec, v in zip(individual, ap, strict=True):
                    rec[method] = v
                f = np.concatenate([fmax(values, b) for b in np.array_split(w, 25)])
                estimates = np.stack([f, w @ ap / w.sum(1)])
                if method == "protloom":
                    baseline = estimates
                    baseline_ap = ap
                    baseline_covered = covered
                if (
                    method == "sequence"
                    and category == "NK"
                    and not np.array_equal(estimates, baseline)
                ):
                    raise ValueError("Annotation channel active for NK")
                results.append(
                    summarize(
                        category,
                        a.value,
                        method,
                        estimates,
                        baseline,
                        len(group),
                        int(covered.sum()),
                    )
                )
                totals[method].append(estimates)
                counts[method] += int(covered.sum())
                if method in ARCHIVES or method in EXTERNAL.values() or method == "proteinfer":
                    both = covered & baseline_covered
                    shared.append(
                        dict(
                            category=category,
                            aspect=a.value,
                            method=method,
                            queries=len(group),
                            common=int(both.sum()),
                            protloom_map=baseline_ap[both].mean() if both.any() else "",
                            comparator_map=ap[both].mean() if both.any() else "",
                        )
                    )
            targets.extend(individual)
            print(category, a, len(group), flush=True)
        mean = {m: np.mean(totals[m], axis=0) for m in METHODS}
        for method, x in mean.items():
            results.append(
                summarize(
                    category, "mean", method, x, mean["protloom"], len(subset), counts[method]
                )
            )
    plot_effects(results)
    write("scores.csv", results)
    write("common.csv", shared)
    write("targets.csv", targets)
    files = [
        ROOT / "targets.fa",
        CAFA / "toi_2025_03.tsv",
        SNAPSHOT / "go-basic.obo",
        *(ROOT / f"{m}.download" for m in ARCHIVES),
        *(ROOT / f"{m}.tsv" for m in EXTERNAL.values()),
        *(ROOT / f"{m}.npz" for m in NETWORKS),
    ]
    manifest = dict(
        inputs=inputs,
        method=MethodConfig().transfer_fingerprint(),
        targets=len(ids),
        queries=len(cases),
        positives=sum(len(c["truth"]) for c in cases),
        draws=DRAWS,
        mlp=json.loads((ROOT / "training.json").read_text()),
        sha256={p.name: sha256_file(p) for p in files},
    )
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
