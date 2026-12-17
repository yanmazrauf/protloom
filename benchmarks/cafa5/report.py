"""Aggregate CAFA5 scores and resample proteins with the same draws across methods."""

import csv
import json
from pathlib import Path

import duckdb
import numpy as np
from cafaeval.parser import gt_exclude_parser, gt_parser, obo_parser, pred_parser, update_toi

from benchmarks.cafa5.score import EXTERNAL
from benchmarks.metrics import average_precision, curves, fmax, interval, resample_weights
from protloom.data.snapshots import sha256_file
from protloom.ontology import Aspect
from research.cafa5 import OUTPUT, PILOTS, ROOT, SIZE, SNAPSHOT, config
from research.evaluation import read_candidates

DEST = Path(__file__).parent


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
    if len(targets) != SIZE or targets & PILOTS or set(gt[ns].ids) != targets:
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
    if candidates != read_candidates(run / "candidates/fixed.tsv"):
        raise ValueError("Ablation requires identical candidates")
    found = sum(
        truth[i, graph.terms_dict[t]["index"]]
        for p, i in gt[ns].ids.items()
        for t in candidates.get(p, {})
    )
    print(aspect.value, "retrieved", found, "of", truth.sum(), flush=True)

    with duckdb.connect(str(cfg.snapshot / "biology.duckdb"), read_only=True) as db:
        hashes = dict(
            db.execute("SELECT canonical_accession, sequence_sha256 FROM proteins").fetchall()
        )
        observed = set(
            db.execute(
                "SELECT canonical_accession,go_id FROM annotations JOIN proteins USING(protein_id)"
            ).fetchall()
        )
    if any(tuple(line.split()) in observed for line in cfg.ground_truth.read_text().splitlines()):
        raise ValueError("Target annotation found in reference")
    ids = sorted(gt[ns].ids, key=gt[ns].ids.get)
    clusters = [hashes[p] for p in ids]
    weights = resample_weights(clusters)
    rows, differences = [], []
    boot, estimates = {}, {}
    for group, methods in [("internal", cfg.methods), ("external", EXTERNAL.values())]:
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
            entries = [e for e in progress if e["method"] == method]
            timing = ["", ""]
            if group == "internal":
                if len(entries) != SIZE or {e["protein"] for e in entries} != targets:
                    raise ValueError(f"Incomplete run for {method}")
                if any(e["status"] not in {"ok", "no_predictions"} for e in entries):
                    raise ValueError(f"Unexpected failure for {method}")
                timing = np.round(np.percentile([e["seconds"] for e in entries], [50, 95]), 4)
            rows.append(
                [
                    aspect.value,
                    method,
                    SIZE,
                    len(set(clusters)),
                    truth.sum(),
                    found if method in {"adaptive", "fixed"} else "",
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
            differences.append([aspect.value, other, metric, round(delta, 5), *interval(samples)])
    return rows, differences


def effect_plot(results):
    """Show the three paired primary contrasts on one symmetric scale."""
    rows = [
        (aspect, delta, low, high)
        for _, contrasts in results
        for aspect, other, metric, delta, low, high in contrasts
        if other == "fixed" and metric == "Fmax"
    ]
    bound = max(0.05, np.ceil(max(abs(v) for row in rows for v in row[2:]) * 20) / 20)

    def x(value):
        return round(360 + value / bound * 180, 2)

    chart = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 214" role="img">',
        "<title>Adaptive minus fixed Fmax with paired 95% bootstrap intervals</title>",
        '<rect width="840" height="214" rx="10" fill="#f6f9fc"/>',
        '<g font-family="Arial,sans-serif" font-size="16" fill="#14324b">',
        '<text x="22" y="30" font-weight="bold">GO aspect</text>',
        '<text x="180" y="30">Favors fixed</text>',
        '<text x="540" y="30" text-anchor="end">Favors adaptive</text>',
        '<text x="590" y="30" font-weight="bold">Fmax difference (95% CI)</text>',
        '<path d="M20 43H820" stroke="#b1bcc8"/>',
    ]
    for value in [-bound, 0, bound]:
        color = "#526479" if value == 0 else "#dce4ec"
        chart.append(f'<path d="M{x(value)} 49V176" stroke="{color}"/>')
        chart.append(f'<text x="{x(value)}" y="198" text-anchor="middle">{value:g}</text>')
    for i, (aspect, point, low, high) in enumerate(rows):
        y = 70 + i * 42
        chart.extend(
            [
                f'<text x="22" y="{y + 5}">{aspect}</text>',
                f'<path d="M{x(low)} {y}H{x(high)}" stroke="#00756e" stroke-width="3"/>',
                f'<circle cx="{x(point)}" cy="{y}" r="6" fill="#00756e"/>',
                f'<text x="590" y="{y + 5}">{point:+.4f} [{low:+.4f}, {high:+.4f}]</text>',
            ]
        )
    chart.append("</g></svg>")
    (DEST / "effects.svg").write_text("\n".join(chart) + "\n", encoding="ascii")


def main():
    graphs = obo_parser(ROOT / "go-basic.obo", ia_file=ROOT / "IA_t0.tsv", orphans=False)
    graphs = update_toi(graphs, OUTPUT / "BP/toi.tsv")
    results = [summarize(a, graphs) for a in Aspect]
    effect_plot(results)
    snapshot = json.loads((SNAPSHOT / "manifest.json").read_text())
    runs = {a.value: json.loads((config(a).output / "run.json").read_text()) for a in Aspect}
    provenance = {
        "inputs_sha256": {r["name"]: r["sha256"] for r in snapshot["sources"]},
        "eligible": json.loads((ROOT / "eligible.json").read_text()),
    }
    for field in ["source_sha256", "model", "versions", "method_fingerprint"]:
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
            "aspect method n sequences positives retrieved fmax low high "
            "weighted_fmax weighted_smin "
            "unit_smin coverage map median_s p95_s",
        ),
        (1, "contrasts", "aspect comparator metric adaptive_minus_comparator low high"),
    ]:
        with (DEST / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header.split())
            for result in results:
                writer.writerows(result[index])


if __name__ == "__main__":
    main()
