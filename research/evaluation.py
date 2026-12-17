"""Official CAFA partial-knowledge evaluator adapter, diagnostics and paired bootstrap.

Primary metrics (F-max, S-min, weighted variants) come from the pinned ``cafaeval``
release (CAFA-evaluator-PK, GPLv3) executed as a separate process; it is never
re-implemented here. Diagnostics (candidate recall, coverage, precision/recall@K,
per-protein average precision) are secondary and defined below.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from contextlib import closing
from itertools import groupby
from pathlib import Path

import numpy as np

from protloom.ontology import ROOTS, Aspect, Ontology
from research.datasets.benchmark import load_benchmark, read_pairs, write_pairs

EVALUATOR = "cafaeval (CAFA-evaluator-PK @ e386b085e204ccfbd75a4f52c1a8b25987d8b465)"


class EvaluatorError(RuntimeError):
    pass


def run_cafaeval(
    obo: Path,
    predictions: Path,
    ground_truth: Path,
    out_dir: Path,
    *,
    known: Path | None = None,
    information_accretion: Path | None = None,
    timeout: int = 3600,
) -> dict[str, list[dict[str, str]]]:
    """Run the official evaluator; returns ``{metric: rows}`` from evaluation_best_*.tsv."""
    pred_dir = predictions if predictions.is_dir() else None
    with tempfile.TemporaryDirectory() as tmp:
        if pred_dir is None:
            pred_dir = Path(tmp) / "pred"
            pred_dir.mkdir()
            shutil.copy(predictions, pred_dir / predictions.name)
        cmd = [
            sys.executable,
            "-m",
            "cafaeval",
            str(obo),
            str(pred_dir),
            str(ground_truth),
            "-out_dir",
            str(out_dir),
            "-threads",
            "1",
        ]
        if known is not None:
            cmd += ["-known", str(known)]
        if information_accretion is not None:
            cmd += ["-ia", str(information_accretion)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)  # noqa: S603
    if proc.returncode != 0:
        raise EvaluatorError(f"cafaeval failed: {proc.stderr[-2000:]}")
    results = {}
    for path in sorted(out_dir.glob("evaluation_best_*.tsv")):
        with path.open(encoding="utf-8") as handle:
            results[path.stem.removeprefix("evaluation_best_")] = list(
                csv.DictReader(handle, delimiter="\t")
            )
    if not results:
        raise EvaluatorError("cafaeval produced no evaluation_best_*.tsv output")
    return results


def _metric_by_namespace(
    results: dict[str, list[dict[str, str]]], method: str, metric: str
) -> dict[str, float]:
    return {
        row["ns"]: float(row[metric])
        for row in results.get(metric, [])
        if Path(row.get("filename", "")).stem == method
    }


def fmax_by_namespace(results: dict[str, list[dict[str, str]]], method: str) -> dict[str, float]:
    return _metric_by_namespace(results, method, "f")


def read_predictions(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(dict)
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        protein, go_id, score = line.split("\t")
        out[protein][go_id] = float(score)
    return dict(out)


def diagnostics(
    predictions: dict[str, dict[str, float]],
    ground_truth: dict[str, set[str]],
    known: dict[str, set[str]],
    ontology: Ontology,
    aspect: Aspect,
    top_k: int,
    *,
    candidates: dict[str, dict[str, set[str]]] | None = None,
) -> dict[str, float]:
    """Secondary metrics over targets with ground truth in ``aspect``.

    Truth is propagated (is_a/part_of) minus roots and known closure. Candidate recall
    uses recorded proposals before scoring, when available. Scored recall uses the
    returned scores. Tied scores enter average precision at the same threshold, and
    unscored positives contribute no recall gain.
    """
    scored_recalls, candidate_recalls, precisions_k, recalls_k, aps = [], [], [], [], []
    covered = scored_hits = candidate_hits = truth_total = 0
    for protein, terms in ground_truth.items():
        known_closure = ontology.closure(known.get(protein, set()))
        truth = {t for t in ontology.closure(terms) if ontology.aspect(t) == aspect} - ROOTS
        truth -= known_closure
        if not truth:
            continue
        scores = {
            g: s
            for g, s in predictions.get(protein, {}).items()
            if g in ontology.terms
            and ontology.aspect(g) == aspect
            and g not in ROOTS
            and g not in known_closure
        }
        covered += bool(scores)
        ranked = sorted(scores, key=lambda g: (-scores[g], g))
        hits = [g in truth for g in ranked]
        positives_scored = sum(hits)
        scored_hits += positives_scored
        truth_total += len(truth)
        scored_recalls.append(positives_scored / len(truth))
        if candidates is not None:
            positives_proposed = len(truth.intersection(candidates.get(protein, {})))
            candidate_hits += positives_proposed
            candidate_recalls.append(positives_proposed / len(truth))
        precisions_k.append(sum(hits[:top_k]) / top_k)
        recalls_k.append(sum(hits[:top_k]) / len(truth))
        seen = true_positives = 0
        ap = 0.0
        for _, terms_at_score in groupby(ranked, key=scores.__getitem__):
            tied = list(terms_at_score)
            new_positives = sum(term in truth for term in tied)
            seen += len(tied)
            true_positives += new_positives
            ap += (new_positives / len(truth)) * (true_positives / seen)
        aps.append(ap)
    n = len(scored_recalls)
    if n == 0:
        return {"targets": 0}
    report = {
        "targets": n,
        "coverage": covered / n,
        "scored_recall_micro": scored_hits / truth_total,
        "scored_recall_macro": float(np.mean(scored_recalls)),
        f"precision_at_{top_k}": float(np.mean(precisions_k)),
        f"recall_at_{top_k}": float(np.mean(recalls_k)),
        "mean_average_precision": float(np.mean(aps)),
    }
    if candidates is not None:
        report["candidate_recall_micro"] = candidate_hits / truth_total
        report["candidate_recall_macro"] = float(np.mean(candidate_recalls))
    return report


def read_candidates(path: Path) -> dict[str, dict[str, set[str]]]:
    """``protein -> GO -> candidate sources`` written by the runner for TabICL arms."""
    out: dict[str, dict[str, set[str]]] = defaultdict(dict)
    if not path.exists():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        protein, go_id, origins = line.split("\t")
        out[protein][go_id] = set(filter(None, origins.split(",")))
    return dict(out)


def channel_availability(progress: Path) -> dict[str, dict[str, dict[str, int]]]:
    """``method -> source -> status -> count`` from the runner's progress log."""
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for line in progress.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        for source, status in entry.get("channels", {}).items():
            per = counts.setdefault(entry["method"], {}).setdefault(source, {})
            per[status] = per.get(status, 0) + 1
    return counts


def source_recall(
    candidates: dict[str, dict[str, set[str]]],
    ground_truth: dict[str, set[str]],
    known: dict[str, set[str]],
    ontology: Ontology,
    aspect: Aspect,
    eligible: dict[str, set[str]] | None = None,
) -> dict[str, dict[str, float]]:
    """Micro candidate recall of truth terms by source (before scoring/propagation).

    ``all``: over every target with truth in the aspect; ``eligible``: only over targets
    whose optional channel for that source was available (when ``eligible`` is given).
    """
    hits: dict[str, dict[str, int]] = defaultdict(lambda: {"all": 0, "eligible": 0})
    totals = {"all": 0}
    exclusive: dict[str, int] = defaultdict(int)
    eligible_totals: dict[str, int] = defaultdict(int)
    for protein, terms in ground_truth.items():
        known_closure = ontology.closure(known.get(protein, set()))
        truth = {t for t in ontology.closure(terms) if ontology.aspect(t) == aspect} - ROOTS
        truth -= known_closure
        if not truth:
            continue
        totals["all"] += len(truth)
        proposed = candidates.get(protein, {})
        sources = {"any"} | {s for origins in proposed.values() for s in origins}
        for source in sources:
            found = sum(
                1 for g in truth if g in proposed and (source == "any" or source in proposed[g])
            )
            hits[source]["all"] += found
            exclusive[source] += sum(proposed.get(g) == {source} for g in truth)
            if eligible is not None and protein in eligible.get(source, set()):
                hits[source]["eligible"] += found
        if eligible is not None:
            for source, proteins in eligible.items():
                if protein in proteins:
                    eligible_totals[source] += len(truth)
    out: dict[str, dict[str, float]] = {}
    for source, h in sorted(hits.items()):
        out[source] = {"recall_all": h["all"] / totals["all"] if totals["all"] else 0.0}
        if source != "any":
            out[source]["unique_observed_hits"] = exclusive[source]
        if eligible is not None and eligible_totals.get(source):
            out[source]["recall_eligible"] = h["eligible"] / eligible_totals[source]
            out[source]["eligible_truth_terms"] = eligible_totals[source]
    out["_denominator"] = {"truth_terms": float(totals["all"])}
    return out


def paired_bootstrap(
    obo: Path,
    pred_a: Path,
    pred_b: Path,
    ground_truth: dict[str, set[str]],
    known: Path | None,
    n_boot: int,
    seed: int,
    work: Path,
) -> dict[str, dict[str, float]]:
    """Percentile CI of F-max(A) − F-max(B) per namespace, resampling proteins with
    replacement (identical resamples for both methods). Each replicate re-runs the
    official evaluator on renamed duplicate proteins."""
    rng = np.random.default_rng(seed)
    proteins = sorted(ground_truth)
    preds = {"a": read_predictions(pred_a), "b": read_predictions(pred_b)}
    known_pairs = read_pairs(known) if known else {}
    diffs: dict[str, list[float]] = defaultdict(list)
    for replicate in range(n_boot):
        sample = rng.choice(proteins, size=len(proteins), replace=True)
        rep_dir = work / f"boot_{replicate}"
        gt, kn = {}, {}
        files = {"a": rep_dir / "pred" / "a.tsv", "b": rep_dir / "pred" / "b.tsv"}
        files["a"].parent.mkdir(parents=True, exist_ok=True)
        handles = {k: v.open("w", encoding="utf-8") for k, v in files.items()}
        for i, protein in enumerate(sample):
            alias = f"{protein}__{i}"
            gt[alias] = ground_truth[protein]
            if protein in known_pairs:
                kn[alias] = known_pairs[protein]
            for key, handle in handles.items():
                for go_id, score in preds[key].get(protein, {}).items():
                    handle.write(f"{alias}\t{go_id}\t{score}\n")
        for handle in handles.values():
            handle.close()
        write_pairs(rep_dir / "gt.tsv", gt)
        known_file = None
        if kn:
            write_pairs(rep_dir / "known.tsv", kn)
            known_file = rep_dir / "known.tsv"
        results = run_cafaeval(
            obo, rep_dir / "pred", rep_dir / "gt.tsv", rep_dir / "out", known=known_file
        )
        fa, fb = fmax_by_namespace(results, "a"), fmax_by_namespace(results, "b")
        for ns in fa.keys() & fb.keys():
            diffs[ns].append(fa[ns] - fb[ns])
        shutil.rmtree(rep_dir)
    return {
        ns: {
            "mean": float(np.mean(v)),
            "ci_low": float(np.percentile(v, 2.5)),
            "ci_high": float(np.percentile(v, 97.5)),
            "replicates": len(v),
        }
        for ns, v in diffs.items()
    }


def _release_rows(benchmark, ontology, aspect, predictions):
    rows = []
    for protein in benchmark.targets:
        known = ontology.closure(benchmark.known.get(protein, set())) | ROOTS
        truth = {
            t
            for t in ontology.closure(benchmark.ground_truth.get(protein, set())) - known
            if ontology.aspect(t) == aspect
        }
        if truth:
            pairs = [
                (score, g in truth)
                for g, score in predictions.get(protein, {}).items()
                if g in ontology.terms and g not in known and ontology.aspect(g) == aspect
            ]
            rows.append((len(truth), pairs))
    return rows


def selective_release(development, held_out, precision_targets, bootstrap=0, seed=0):
    """Choose maximum-release thresholds on validation. Resample held-out proteins as units."""
    levels: dict[float, list[int]] = {}
    for _, pairs in development:
        for score, hit in pairs:
            counts = levels.setdefault(score, [0, 0])
            counts[0] += 1
            counts[1] += int(hit)
    points = []
    released = hits = 0
    for score in sorted(levels, reverse=True):
        n, correct = levels[score]
        released += n
        hits += correct
        points.append((score, hits / released))
    results = []
    for target in precision_targets:
        if not 0 < target <= 1:
            raise ValueError("Observed precision target must be in (0, 1]")
        threshold = min((s for s, p in points if p >= target), default=None)
        counts = []
        for total, pairs in held_out:
            kept = [hit for score, hit in pairs if threshold is not None and score >= threshold]
            counts.append(
                (total, len(pairs), sum(hit for _, hit in pairs), len(kept), sum(kept), bool(kept))
            )
        matrix = np.array(counts, dtype=int).reshape(-1, 6)
        total, ranked, all_hits, retained, observed, covered = matrix.sum(axis=0).tolist()
        ci = []
        rng = np.random.default_rng(seed)
        for _ in range(bootstrap if len(matrix) else 0):
            sample = matrix[rng.integers(len(matrix), size=len(matrix))].sum(axis=0)
            if sample[3]:
                ci.append(float(sample[4] / sample[3]))
        results.append(
            dict(
                target_precision=target,
                threshold=threshold,
                eligible_proteins=len(matrix),
                released_terms=retained,
                observed_hits=observed,
                observed_precision=observed / retained if retained else None,
                observed_precision_ci95=np.percentile(ci, [2.5, 97.5]).tolist() if ci else None,
                coverage=covered / len(matrix) if len(matrix) else None,
                terms_per_protein=retained / len(matrix) if len(matrix) else None,
                retained_fraction=retained / ranked if ranked else None,
                recall_loss=(all_hits - observed) / total if total else None,
            )
        )
    return results


def evaluate_run(run_dir: Path, config) -> dict:
    """Official metrics per method and knowledge category, diagnostics and bootstrap CIs."""
    from protloom.data.snapshots import Snapshot

    with closing(Snapshot(config.snapshot)) as snapshot:
        ontology = snapshot.ontology
        obo = snapshot.path / "go-basic.obo"
    benchmark = load_benchmark(config.targets, config.known, config.ground_truth)
    evaluated = set(benchmark.targets[: config.limit_proteins])
    benchmark.ground_truth = {
        p: terms for p, terms in benchmark.ground_truth.items() if p in evaluated
    }
    benchmark.known = {p: terms for p, terms in benchmark.known.items() if p in evaluated}
    eval_dir = run_dir / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    report: dict = {"evaluator": EVALUATOR, "official": {}, "diagnostics": {}, "bootstrap": {}}

    # Ground truth split by CAFA knowledge category per aspect.
    by_category: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for protein, terms in benchmark.ground_truth.items():
        for aspect in config.aspects:
            in_aspect = {t for t in terms if t in ontology.terms and ontology.aspect(t) == aspect}
            if in_aspect:
                category = benchmark.category(protein, aspect, ontology)
                by_category[category].setdefault(protein, set()).update(in_aspect)
    known_file = eval_dir / "known.tsv"
    write_pairs(known_file, benchmark.known)
    pred_dir = run_dir / "predictions"
    for category, gt in sorted(by_category.items()):
        gt_file = eval_dir / f"ground_truth_{category}.tsv"
        write_pairs(gt_file, gt)
        results = run_cafaeval(
            obo,
            pred_dir,
            gt_file,
            eval_dir / f"cafaeval_{category}",
            known=known_file if category == "PK" else None,
            information_accretion=config.information_accretion,
        )
        report["official"][category] = {
            "targets": len(gt),
            "fmax": {m: fmax_by_namespace(results, m) for m in config.methods},
            "fmax_weighted": {m: _metric_by_namespace(results, m, "f_w") for m in config.methods},
            "smin": {m: _metric_by_namespace(results, m, "s") for m in config.methods},
        }
        if config.evaluation.bootstrap and category in config.evaluation.bootstrap_categories:
            report["bootstrap"][category] = {
                f"{a}-vs-{b}": paired_bootstrap(
                    obo,
                    pred_dir / f"{a}.tsv",
                    pred_dir / f"{b}.tsv",
                    gt,
                    known_file if category == "PK" else None,
                    config.evaluation.bootstrap,
                    config.evaluation.seed,
                    eval_dir / "bootstrap",
                )
                for a, b in config.evaluation.contrasts
                if (pred_dir / f"{a}.tsv").exists() and (pred_dir / f"{b}.tsv").exists()
            }
    availability = channel_availability(run_dir / "progress.jsonl")
    report["channels"] = availability
    report["source_recall"] = {}
    eligible_by_method: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for line in (run_dir / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        for source, status in entry.get("channels", {}).items():
            if status == "available":
                eligible_by_method[entry["method"]][source].add(entry["protein"])
    for name in config.methods:
        candidate_file = run_dir / "candidates" / f"{name}.tsv"
        cands = read_candidates(candidate_file) if candidate_file.is_file() else None
        if cands is not None:
            report["source_recall"][name] = {
                a.value: source_recall(
                    cands,
                    benchmark.ground_truth,
                    benchmark.known,
                    ontology,
                    a,
                    dict(eligible_by_method.get(name, {})),
                )
                for a in config.aspects
            }
        preds = read_predictions(pred_dir / f"{name}.tsv")
        report["diagnostics"][name] = {
            a.value: diagnostics(
                preds,
                benchmark.ground_truth,
                benchmark.known,
                ontology,
                a,
                config.evaluation.top_k,
                candidates=cands,
            )
            for a in config.aspects
        }
    if config.evaluation.validation_run is not None:
        from research.runner import RunConfig

        val_dir = config.evaluation.validation_run
        val_manifest = json.loads((val_dir / "run.json").read_text(encoding="utf-8"))
        test_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        val = RunConfig.model_validate(val_manifest["config"])
        if any(
            val_manifest[key] != test_manifest[key]
            for key in ("snapshot", "model", "method_fingerprint", "code_commit")
        ):
            raise ValueError("Validation and holdout require the same snapshot, model and method")
        dev = load_benchmark(val.targets, val.known, val.ground_truth)
        dev.targets = dev.targets[: val.limit_proteins]
        benchmark.targets = benchmark.targets[: config.limit_proteins]
        if set(dev.targets) & set(benchmark.targets):
            raise ValueError("Validation and held-out targets overlap")
        report["selective_release"] = {}
        for spec in config.specs():
            if spec.name not in val.methods or config.method_config(spec) != val.method_config(
                spec
            ):
                raise ValueError("Missing matching validation arm")
            paths = [d / "predictions" / f"{spec.name}.tsv" for d in (val_dir, run_dir)]
            dev_preds, test_preds = map(read_predictions, paths)
            report["selective_release"][spec.name] = {
                a.value: selective_release(
                    _release_rows(dev, ontology, a, dev_preds),
                    _release_rows(benchmark, ontology, a, test_preds),
                    config.evaluation.precision_targets,
                    config.evaluation.bootstrap,
                    config.evaluation.seed,
                )
                for a in config.aspects
            }
    (run_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report
