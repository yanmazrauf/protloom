"""Aggregate CAFA5 scores and resample proteins with the same draws across methods."""

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
from cafaeval.parser import gt_exclude_parser, gt_parser, obo_parser, pred_parser, update_toi

from benchmarks.cafa5.score import EXTERNAL
from benchmarks.metrics import DRAWS, average_precision, curves, fmax, interval
from benchmarks.plot import effect_plot
from protloom.config import MethodConfig
from protloom.data.snapshots import sha256_file
from protloom.ontology import Aspect
from research.cafa5 import COHORT, EXCLUDED, OUTPUT, PER_TAXON, ROOT, SIZE, SNAPSHOT, TAXA, config
from research.evaluation import read_candidates

DEST = Path(__file__).parent


def stratified_draws(taxa, draws=DRAWS):
    """Resample distinct sequences within species. Every method shares the draws."""
    rng = np.random.default_rng(0)
    weights = np.zeros((draws, len(taxa)), dtype=int)
    for taxon in TAXA:
        mask = taxa == taxon
        if mask.sum() != PER_TAXON:
            raise ValueError(f"Unexpected sample size for taxon {taxon}")
        weights[:, mask] = rng.multinomial(PER_TAXON, np.full(PER_TAXON, 1 / PER_TAXON), size=draws)
    return weights


def summarize(aspect, graphs):
    cfg = config(aspect)
    run = cfg.output
    targets = set(cfg.targets.read_text().split())
    identity = json.loads((run / "run-identity.json").read_text())
    for path in [cfg.targets, cfg.known, cfg.ground_truth]:
        if sha256_file(path) != identity["inputs"][str(path)]:
            raise ValueError(f"Benchmark file changed since inference: {path}")
    if identity["snapshot"] != sha256_file(SNAPSHOT / "manifest.json"):
        raise ValueError("Snapshot changed since inference")
    gt = gt_parser(cfg.ground_truth, graphs)
    (ns,) = gt
    graph = graphs[ns]
    if (
        len(targets) != SIZE
        or targets & set(EXCLUDED.read_text().split())
        or set(gt[ns].ids) != targets
    ):
        raise ValueError("Unexpected test cohort")
    known = gt_exclude_parser(cfg.known, gt, graphs)[ns].matrix
    eligible = np.zeros_like(known)
    eligible[:, graph.toi] = True
    eligible &= ~known
    truth = gt[ns].matrix & eligible
    manifest = json.loads((run / "run.json").read_text())
    if manifest["model_error"] or manifest["targets"] != SIZE:
        raise ValueError("Model unavailable or run incomplete")
    progress = [json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()]
    candidates = read_candidates(run / "candidates/adaptive.tsv")
    if manifest["method_fingerprint"] != MethodConfig().fingerprint():
        raise ValueError("Study configuration differs from production")
    if not truth.any(axis=1).all() or identity["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Missing eligible terms or inconsistent prediction code")
    found = sum(
        truth[i, graph.terms_dict[t]["index"]]
        for p, i in gt[ns].ids.items()
        for t in candidates.get(p, {})
    )
    print(aspect.value, "retrieved", found, "of", truth.sum(), flush=True)

    with duckdb.connect(str(cfg.snapshot / "biology.duckdb"), read_only=True) as db:
        records = db.execute(
            "SELECT canonical_accession, sequence_sha256, organism_id FROM proteins"
        ).fetchall()
        hashes = {p: h for p, h, _ in records}
        organisms = {p: t for p, _, t in records}
        observed = set(
            db.execute(
                "SELECT canonical_accession,go_id FROM annotations JOIN proteins USING(protein_id)"
            ).fetchall()
        )
    if any(tuple(line.split()) in observed for line in cfg.ground_truth.read_text().splitlines()):
        raise ValueError("Target annotation found in reference")
    ids = sorted(gt[ns].ids, key=gt[ns].ids.get)
    clusters = [hashes[p] for p in ids]
    previous = {hashes[p] for p in EXCLUDED.read_text().split() if p in hashes}
    if len(set(clusters)) != SIZE or set(clusters) & previous:
        raise ValueError("Repeated or previously tested sequence")
    taxa = np.array([organisms[p] for p in ids])
    weights = stratified_draws(taxa)
    rows, differences, target_rows, species = [], [], [], []
    boot, estimates = {}, {}
    for group, methods in [("internal", [*cfg.methods, "tabicl"]), ("external", EXTERNAL.values())]:
        with (run / group / "evaluation_all.tsv").open() as handle:
            official = list(csv.DictReader(handle, delimiter="\t"))
        folder = run / "predictions" if group == "internal" else OUTPUT / "external"
        for method in methods:
            records = [r for r in official if Path(r["filename"]).stem == method and r["ns"] == ns]
            if not records:
                raise ValueError(f"No evaluator output for {method}")
            path = folder / f"{method}.tsv"
            scores = pred_parser(path, graphs, gt, "fill")[ns].matrix
            scores[~eligible] = 0
            values = curves(scores, truth)
            point = fmax(values, np.ones((1, SIZE)))[0]
            if abs(point - max(float(r["f"]) for r in records)) > 0.000051:
                raise ValueError(f"Fmax disagrees with CAFA evaluator for {method}")
            ap = np.array([average_precision(s, t) for s, t in zip(scores, truth, strict=True)])
            boot_f = np.concatenate([fmax(values, w) for w in np.split(weights, 20)])
            boot[method] = (boot_f, weights @ ap / weights.sum(1))
            estimates[method] = (point, ap.mean())
            for taxon, name in TAXA.items():
                mask = taxa == taxon
                species.append(
                    [
                        aspect.value,
                        name,
                        "protloom" if method == "adaptive" else method,
                        int(mask.sum()),
                        int(truth[mask].sum()),
                        round(fmax(values, mask[None, :].astype(float))[0], 5),
                        round(ap[mask].mean(), 5),
                        round(values[2, mask, 0].mean(), 5),
                    ]
                )
            entries = [e for e in progress if e["method"] == method]
            timing = ["", "", ""]
            for i, protein in enumerate(ids):
                target_rows.append(
                    [
                        aspect.value,
                        TAXA[organisms[protein]],
                        protein,
                        "protloom" if method == "adaptive" else method,
                        int(truth[i].sum()),
                        int((scores[i] > 0).sum()),
                        int(((scores[i] > 0) & truth[i]).sum()),
                        round(float(ap[i]), 7),
                    ]
                )
            if group == "internal" and method != "tabicl":
                if len(entries) != SIZE or {e["protein"] for e in entries} != targets:
                    raise ValueError(f"Incomplete run for {method}")
                if any(e["status"] not in {"ok", "no_predictions"} for e in entries):
                    raise ValueError(f"Unexpected failure for {method}")
                # The host suspended during one CC prediction. Keep its biological scores.
                elapsed = [e["seconds"] for e in entries if e["seconds"] < 3600]
                timing = [len(elapsed), *np.round(np.percentile(elapsed, [50, 95]), 4)]
            rows.append(
                [
                    aspect.value,
                    "protloom" if method == "adaptive" else method,
                    SIZE,
                    len(set(clusters)),
                    truth.sum(),
                    int(((scores > 0) & truth).sum()),
                    round(point, 5),
                    *interval(boot_f),
                    max(float(r["f_w"]) for r in records),
                    min(float(r["s_w"]) for r in records),
                    min(float(r["s"]) for r in records),
                    max(float(r["cov"]) for r in records),
                    round(ap.mean(), 5),
                    *timing,
                ]
            )
    for other in list(estimates)[1:]:
        for k, metric in enumerate(["Fmax", "MAP"]):
            delta = estimates["adaptive"][k] - estimates[other][k]
            samples = boot["adaptive"][k] - boot[other][k]
            adjusted = ["", ""]
            if other == "knn" and metric == "Fmax":
                tail = 0.05 / (2 * len(Aspect))
                adjusted = np.round(np.quantile(samples, [tail, 1 - tail]), 5).tolist()
            differences.append(
                [aspect.value, other, metric, round(delta, 5), *interval(samples), *adjusted]
            )
    return rows, differences, target_rows, species


def main():
    graphs = obo_parser(ROOT / "go-basic.obo", ia_file=ROOT / "IA_t0.tsv", orphans=False)
    graphs = update_toi(graphs, OUTPUT / "BP/toi.tsv")
    results = [summarize(a, graphs) for a in Aspect]
    effects = [
        (f"{aspect}  Fmax", delta, low, high)
        for _, contrasts, _, _ in results
        for aspect, other, metric, delta, _, _, low, high in contrasts
        if other == "knn" and metric == "Fmax"
    ]
    effect_plot(DEST / "effects.svg", effects, "10-NN", "ProtLoom", "98.33%")
    snapshot = json.loads((SNAPSHOT / "manifest.json").read_text())
    runs = {a.value: json.loads((config(a).output / "run.json").read_text()) for a in Aspect}
    provenance = {
        "per_taxon": PER_TAXON,
        "taxa": TAXA,
        "draws": DRAWS,
        "exclusions_sha256": sha256_file(EXCLUDED),
        "snapshot_sha256": sha256_file(SNAPSHOT / "manifest.json"),
        "estimators": MethodConfig().model.n_estimators,
        "inputs_sha256": {r["name"]: r["sha256"] for r in snapshot["sources"]},
        "eligible": json.loads((COHORT / "eligible.json").read_text()),
    }
    for field in ["code_commit", "source_sha256", "model", "versions", "method_fingerprint"]:
        if any(run[field] != runs["BP"][field] for run in runs.values()):
            raise ValueError(f"Mixed runs for {field}")
        provenance[field] = runs["BP"][field]
    provenance["files_sha256"] = {
        path.as_posix(): sha256_file(path)
        for aspect in Aspect
        for path in [
            config(aspect).targets,
            config(aspect).known,
            config(aspect).ground_truth,
            *sorted((config(aspect).output / "predictions").glob("*.tsv")),
        ]
    }
    for path in sorted((OUTPUT / "external").glob("*.tsv")):
        provenance["files_sha256"][path.as_posix()] = sha256_file(path)
    (DEST / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for index, name, header in [
        (
            0,
            "scores",
            "aspect method n sequences positives hits fmax low high "
            "weighted_fmax weighted_smin "
            "unit_smin coverage map timed_n median_s p95_s",
        ),
        (
            1,
            "contrasts",
            "aspect comparator metric protloom_minus_comparator low high "
            "adjusted_low adjusted_high",
        ),
        (2, "targets", "aspect organism accession method positives scored hits average_precision"),
        (3, "species", "aspect organism method targets positives fmax map coverage"),
    ]:
        with (DEST / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header.split())
            for result in results:
                writer.writerows(result[index])


if __name__ == "__main__":
    main()
