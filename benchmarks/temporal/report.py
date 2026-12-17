"""Paired evaluation on time-separated annotations from the production ensemble."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
from cafaeval.parser import gt_exclude_parser, gt_parser, obo_parser, pred_parser

from benchmarks.metrics import average_precision, curves, fmax, interval, resample_weights
from protloom.data.preparation import iter_gaf
from protloom.data.snapshots import sha256_file
from protloom.ontology import Aspect, is_policy_positive
from research.datasets.benchmark import read_pairs
from research.temporal import CUTOFF, END, ROOT, SNAPSHOT, TAXA, config, dated_gaf, settings

HERE = Path(__file__).parent
NAMES = {"adaptive": "ProtLoom", "knn": "ProtT5 10-NN", "frequency": "Frequency"}


def validate(cfg):
    run = json.loads((cfg.output / "run.json").read_text())
    identity = json.loads((cfg.output / "run-identity.json").read_text())
    if run["method_fingerprint"] != settings().fingerprint() or run["model_error"]:
        raise ValueError("Production model mismatch")
    if sha256_file(SNAPSHOT / "manifest.json") != identity["snapshot"]:
        raise ValueError("Snapshot changed after prediction")
    for path in (cfg.targets, cfg.known, cfg.ground_truth):
        if sha256_file(path) != identity["inputs"][str(path)]:
            raise ValueError(f"Input changed: {path}")
    visible = read_pairs(cfg.known)
    truth = read_pairs(cfg.ground_truth)
    if set(cfg.targets.read_text().split()) != set(truth) or any(
        terms & visible.get(p, set()) for p, terms in truth.items()
    ):
        raise ValueError("Invalid test split")
    return run


def largest_sources():
    """Identify the most frequent direct evidence reference by distinct target count."""
    truth = {a: read_pairs(config(a).ground_truth) for a in Aspect}
    ids = set().union(*(set(labels) for labels in truth.values()))
    groups = {a: defaultdict(set) for a in Aspect}
    cohort = json.loads((ROOT / "cohort.json").read_text())
    for name in TAXA:
        path, _ = dated_gaf(name, "after")
        if sha256_file(path) != cohort[name]["sha256"]:
            raise ValueError(f"Changed evaluation archive: {name}")
        for row in iter_gaf(path, ids):
            if not CUTOFF.replace("-", "") < row.date <= END.replace("-", ""):
                continue
            if not is_policy_positive(row.evidence_code, row.relation, row.negated, "experimental"):
                continue
            aspect = Aspect.from_gaf(row.aspect)
            if row.go_id in truth[aspect].get(row.accession, set()):
                groups[aspect][row.reference].add(row.accession)
    return {a: max(group.items(), key=lambda x: (len(x[1]), x[0])) for a, group in groups.items()}


def diagnose(aspect, model, neighbors, truth, weights):
    """Post hoc comparison on the same propagated and masked score matrices."""
    hits = truth & (model > 0)
    extra = truth & ~hits & (neighbors > 0)
    combined = (model + neighbors) / 2
    ap = np.array([average_precision(s, t) for s, t in zip(combined, truth, strict=True)])
    contrasts = []
    for scores in (neighbors, model):
        baseline = np.array([average_precision(s, t) for s, t in zip(scores, truth, strict=True)])
        contrasts.extend(interval(weights @ (ap - baseline) / weights.sum(1)))
    values = curves(combined, truth)
    return [
        aspect.value,
        len(truth),
        truth.sum(),
        hits.sum(),
        (~hits.any(axis=1)).sum(),
        extra.sum(),
        round((hits.sum(axis=1) / truth.sum(axis=1)).mean(), 5),
        round(fmax(values, np.ones((1, len(truth))))[0], 5),
        round(ap.mean(), 5),
        *contrasts,
    ]


def summarize(aspect, graphs, proteins, source):
    cfg = config(aspect)
    run = validate(cfg)
    gt = gt_parser(cfg.ground_truth, graphs)
    (ns,) = gt
    excluded = gt_exclude_parser(cfg.known, gt, graphs)[ns].matrix
    allowed = np.zeros_like(excluded)
    allowed[:, graphs[ns].toi] = True
    allowed &= ~excluded
    truth = gt[ns].matrix & allowed
    ids = sorted(gt[ns].ids, key=gt[ns].ids.get)
    if len(ids) != run["targets"] or not truth.any(axis=1).all():
        raise ValueError("An evaluation target has no new term")
    weights = resample_weights([proteins[p][1] for p in ids])
    taxa = np.array([proteins[p][0] for p in ids])
    draws = np.split(weights, 20)
    reference, linked = source
    remaining = np.array([p not in linked for p in ids])
    sensitivity = [aspect.value, reference, len(linked), remaining.sum()]
    entries = [
        json.loads(line) for line in (cfg.output / "progress.jsonl").read_text().splitlines()
    ]
    estimates, samples, by_species = {}, {}, {}
    matrices = {}
    rows = []
    for name, label in NAMES.items():
        method = [e for e in entries if e["method"] == name]
        if len(method) != len(ids) or {e["protein"] for e in method} != set(ids):
            raise ValueError("Incomplete run")
        if any(e["status"] not in {"ok", "no_predictions", "missing_embedding"} for e in method):
            raise ValueError("Unexpected prediction failure")
        file = cfg.output / "predictions" / f"{name}.tsv"
        scores = pred_parser(file, graphs, gt, "fill")[ns].matrix
        scores[~allowed] = 0
        if name in {"adaptive", "knn"}:
            matrices[name] = scores
        values = curves(scores, truth)
        estimates[name] = fmax(values, np.ones((1, len(ids))))[0]
        sensitivity.append(round(fmax(values, remaining[None, :].astype(float))[0], 5))
        samples[name] = np.concatenate([fmax(values, w) for w in draws])
        ap = np.array([average_precision(s, t) for s, t in zip(scores, truth, strict=True)])
        by_species[name] = ap
        # A host interruption affected one wall time. Retain every prediction.
        latencies = [e["seconds"] for e in method if e["seconds"] < 3600]
        rows.append(
            [
                aspect.value,
                label,
                len(ids),
                truth.sum(),
                round(estimates[name], 5),
                *interval(samples[name]),
                round(ap.mean(), 5),
                round(values[2, :, 0].mean(), 5),
                len(latencies),
                *np.round(np.percentile(latencies, [50, 95]), 4),
            ]
        )
    delta = samples["adaptive"] - samples["knn"]
    paired = [aspect.value, round(estimates["adaptive"] - estimates["knn"], 5), *interval(delta)]
    ap_delta = by_species["adaptive"] - by_species["knn"]
    paired.extend([round(ap_delta.mean(), 5), *interval(weights @ ap_delta / weights.sum(1))])
    species = []
    for species_name, taxon in TAXA.items():
        mask = taxa == taxon
        if mask.any():
            species.append(
                [
                    aspect.value,
                    species_name,
                    mask.sum(),
                    *[round(ap[mask].mean(), 5) for ap in by_species.values()],
                ]
            )
    diagnostic = diagnose(aspect, matrices["adaptive"], matrices["knn"], truth, weights)
    return rows, paired, species, sensitivity, diagnostic


def main():
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    with duckdb.connect(str(SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        latest = db.execute("SELECT max(annotation_date) FROM annotations").fetchone()[0]
        if latest > CUTOFF.replace("-", "") or manifest["cutoff"] != CUTOFF:
            raise ValueError("Reference contains future annotations")
        proteins = {
            p: (t, h)
            for p, t, h in db.execute(
                "SELECT canonical_accession, organism_id, sequence_sha256 FROM proteins"
            ).fetchall()
        }
    sources = largest_sources()
    graphs = obo_parser(SNAPSHOT / "go-basic.obo", orphans=False)
    scores, contrasts, species, sensitivity = [], [], [], []
    diagnostics = []
    for aspect in Aspect:
        rows, paired, groups, reduced, diagnostic = summarize(
            aspect, graphs, proteins, sources[aspect]
        )
        diagnostics.append(diagnostic)
        sensitivity.append(reduced)
        scores.extend(rows)
        contrasts.append(paired)
        species.extend(groups)
    for name, rows, header in [
        (
            "scores",
            scores,
            "aspect method targets positives fmax low high map coverage timed median_s p95_s",
        ),
        (
            "diagnostics",
            diagnostics,
            "aspect targets positives returned no_hit extra_knn map_ceiling "
            "blend_fmax blend_map blend_vs_knn_map_low blend_vs_knn_map_high "
            "blend_vs_model_map_low blend_vs_model_map_high",
        ),
        ("paired", contrasts, "aspect fmax_delta fmax_low fmax_high map_delta map_low map_high"),
        ("species", species, "aspect organism targets protloom_map knn_map frequency_map"),
        ("sensitivity", sensitivity, "aspect reference removed remaining protloom knn frequency"),
    ]:
        with (HERE / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)
    runs = [validate(config(a)) for a in Aspect]
    if len({r["source_sha256"] for r in runs}) != 1:
        raise ValueError("Mixed prediction code")
    record = dict(
        cutoff=CUTOFF,
        end=END,
        reference=manifest["sources"],
        test=json.loads((ROOT / "cohort.json").read_text()),
        estimators=settings().model.n_estimators,
        **{k: runs[0][k] for k in ["source_sha256", "model", "method_fingerprint", "versions"]},
    )
    record["sha256"] = {
        path.as_posix(): sha256_file(path)
        for a in Aspect
        for path in [
            config(a).targets,
            config(a).known,
            config(a).ground_truth,
            *sorted((config(a).output / "predictions").glob("*.tsv")),
        ]
    }
    (HERE / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
