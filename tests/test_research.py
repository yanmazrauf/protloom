import shutil
import socket

import pytest

from protloom.config import MethodConfig
from protloom.ontology import Aspect, Ontology
from research.datasets.benchmark import (
    load_benchmark,
    make_temporal_benchmark,
    mask_known,
)
from research.evaluation import diagnostics, evaluate_run, fmax_by_namespace, run_cafaeval
from research.run_artifacts import RunArtifacts
from research.runner import RunConfig, run
from tests.conftest import ridge_scorer
from tests.snapshot_fixture import build_fixture_snapshot


def test_resume_discards_output_from_an_unfinished_prediction(tmp_path):
    identity = {"snapshot": "fixture"}
    artifacts = RunArtifacts(tmp_path, ["adaptive"], identity)
    artifacts.record(
        {"method": "adaptive", "protein": "committed", "status": "ok", "n": 1, "seconds": 0.2},
        {"GO:0000001": 0.8},
        {"GO:0000001": ["neighbor"]},
    )
    predicted = tmp_path / "predictions" / "adaptive.tsv"
    candidates = tmp_path / "candidates" / "adaptive.tsv"
    with predicted.open("a", encoding="utf-8") as handle:
        handle.write("unfinished\tGO:0000002\t0.1")
    with candidates.open("a", encoding="utf-8") as handle:
        handle.write("unfinished\tGO:0000002\tneighbor\n")
    with artifacts.progress.open("a", encoding="utf-8") as handle:
        handle.write('{"method": "adaptive", "protein": "unfinished"')

    resumed = RunArtifacts(tmp_path, ["adaptive"], identity)
    assert resumed.completed == {("adaptive", "committed")}
    assert predicted.read_text().splitlines() == ["committed\tGO:0000001\t0.800000"]
    assert candidates.read_text().splitlines() == ["committed\tGO:0000001\tneighbor"]
    assert len(resumed.progress.read_text().splitlines()) == 1


TINY_OBO = """format-version: 1.2

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0000001
name: a
namespace: biological_process
is_a: GO:0008150

[Term]
id: GO:0000002
name: b
namespace: biological_process
is_a: GO:0000001

[Term]
id: GO:0000003
name: c
namespace: biological_process
is_a: GO:0008150
"""


def test_diagnostics_separates_candidates_and_scored_terms_and_groups_ties(tmp_path):
    obo = tmp_path / "go.obo"
    obo.write_text(TINY_OBO)
    ontology = Ontology.from_obo(obo)
    predictions = {"P1": {"GO:0000002": 0.5, "GO:0000003": 0.5, "GO:0008150": 1.0}}
    truth = {"P1": {"GO:0000002"}, "P2": {"GO:0000003"}}
    known = {"P1": {"GO:0000001"}}
    candidates = {
        "P1": {"GO:0000002": {"neighbor"}, "GO:0000003": {"neighbor"}},
        "P2": {"GO:0000003": {"neighbor"}},
    }

    report = diagnostics(predictions, truth, known, ontology, Aspect.BP, 2, candidates=candidates)
    assert report["candidate_recall_micro"] == 1.0
    assert report["scored_recall_micro"] == 0.5
    assert report["coverage"] == 0.5
    assert report["precision_at_2"] == 0.25
    assert report["mean_average_precision"] == 0.25  # A tied TP and FP, then an unscored TP.

    untracked = diagnostics(predictions, truth, known, ontology, Aspect.BP, 2)
    assert "candidate_recall_micro" not in untracked


def test_official_evaluator_adapter_on_hand_checked_example(tmp_path):
    obo = tmp_path / "go.obo"
    obo.write_text(TINY_OBO)
    gt = tmp_path / "gt.tsv"
    gt.write_text("P1\tGO:0000002\n")
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "exact.tsv").write_text("P1\tGO:0000002\t0.9\n")  # propagates to GO:0000001
    (pred / "wrong.tsv").write_text("P1\tGO:0000003\t0.8\n")
    ia = tmp_path / "ia.tsv"
    ia.write_text("GO:0008150\t0\nGO:0000001\t1\nGO:0000002\t1\nGO:0000003\t1\n")
    results = run_cafaeval(obo, pred, gt, tmp_path / "out", information_accretion=ia)
    from research.evaluation import _metric_by_namespace

    assert _metric_by_namespace(results, "exact", "s") == {"biological_process": pytest.approx(0)}
    assert _metric_by_namespace(results, "exact", "f_w") == {"biological_process": pytest.approx(1)}
    assert fmax_by_namespace(results, "exact") == {"biological_process": pytest.approx(1.0)}
    # Both sides propagate to the root, which the default evaluator settings count:
    # predicted {C, root} vs truth {B, A, root} -> P = 1/2, R = 1/3, F = 0.4.
    assert fmax_by_namespace(results, "wrong") == {"biological_process": pytest.approx(0.4)}


@pytest.fixture(scope="module")
def research_setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("research")
    path, _ = build_fixture_snapshot(
        root, "research-2018", MethodConfig(), cutoff="2018-01-01", kind="research"
    )
    ontology = Ontology.from_obo(path / "go-basic.obo")
    bench_dir = root / "bench"
    bench = make_temporal_benchmark(
        root / "fixture-sources" / "annotations.gaf.gz",
        ontology,
        "2018-01-01",
        "2024-12-31",
        bench_dir,
    )
    return root, path, bench_dir, bench, ontology


def test_temporal_benchmark_isolates_future(research_setup):
    _, path, _, bench, ontology = research_setup
    assert bench.targets
    import duckdb

    con = duckdb.connect(str(path / "biology.duckdb"), read_only=True)
    assert (
        con.execute(
            "SELECT count(*) FROM annotations WHERE annotation_date > '20180101'"
        ).fetchone()[0]
        == 0
    )
    con.close()
    for protein, truth in bench.ground_truth.items():
        assert not truth & ontology.closure(bench.known.get(protein, set()))


def test_knowledge_masking_is_nested_and_never_reveals_targets(research_setup):
    _, _, _, bench, ontology = research_setup
    previous: dict[str, set[str]] = {}
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        revealed = mask_known(bench, ontology, fraction, seed=1)
        for protein, terms in revealed.items():
            assert previous.get(protein, set()) <= terms
            future = bench.ground_truth[protein]
            assert not any(ontology.entails(t, f) for t in terms for f in future)
        previous = revealed
    assert mask_known(bench, ontology, 0.0, seed=1) == {}


def _config(root, path, bench_dir, methods, **extra):
    return RunConfig(
        name="smoke",
        snapshot=path,
        targets=bench_dir / "targets.tsv",
        known=bench_dir / "known.tsv",
        ground_truth=bench_dir / "ground_truth.tsv",
        output=root / "results",
        methods=methods,
        limit_proteins=12,
        lightgbm_pseudo_queries=10,
        **extra,
    )


def test_runner_end_to_end_resumable_offline_and_evaluated(research_setup, monkeypatch):
    root, path, bench_dir, _, _ = research_setup
    targets = bench_dir / "targets.tsv"
    ids = targets.read_text().split()
    if "X0S003" not in ids:  # a target without embedding must be reported, not skipped
        targets.write_text("\n".join(["X0S003", *ids]) + "\n")

    def no_network(*_args, **_kwargs):
        raise AssertionError("research mode must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    methods = ["adaptive", "fixed", "knn", "frequency", "lightgbm"]
    config = _config(
        root,
        path,
        bench_dir,
        methods,
        evaluation={"bootstrap": 2, "contrasts": [("adaptive", "fixed")]},
    )
    shutil.rmtree(config.output, ignore_errors=True)
    out = run(config, scorer_factory=lambda: ridge_scorer)
    lines = (out / "progress.jsonl").read_text().splitlines()
    assert len(lines) == 12 * len(methods)
    assert sum('"protein": "X0S003"' in ln and "missing_embedding" in ln for ln in lines) == len(
        methods
    )
    first = (out / "predictions" / "adaptive.tsv").read_text()
    run(config, scorer_factory=lambda: ridge_scorer)  # resume: nothing recomputed
    assert (out / "predictions" / "adaptive.tsv").read_text() == first
    assert len((out / "progress.jsonl").read_text().splitlines()) == len(lines)
    import json

    manifest = json.loads((out / "run.json").read_text())
    assert manifest["snapshot"]["kind"] == "research"
    assert manifest["model"] == "injected-test-scorer"
    monkeypatch.undo()
    report = evaluate_run(out, config)
    assert report["official"] and report["diagnostics"]["adaptive"]
    some = next(iter(report["official"].values()))
    assert set(some["fmax"]) == set(methods)
    assert all(0.0 <= v <= 1.0 for m in some["fmax"].values() for v in m.values())


def test_runner_records_model_unavailable_without_fallback(research_setup):
    root, path, bench_dir, _, _ = research_setup
    config = _config(root, path, bench_dir, ["adaptive", "knn"])
    config.output = root / "results-nomodel"
    out = run(config)  # no model_dir configured
    progress = (out / "progress.jsonl").read_text()
    assert '"method": "adaptive"' in progress and "model_unavailable" in progress
    assert not (out / "predictions" / "adaptive.tsv").exists()
    assert (out / "predictions" / "knn.tsv").exists()


def test_runner_refuses_product_snapshots(tmp_path):
    path, _ = build_fixture_snapshot(tmp_path, "prod", MethodConfig(), kind="production")
    bench = tmp_path / "b"
    bench.mkdir()
    for name in ("targets.tsv", "known.tsv", "ground_truth.tsv"):
        (bench / name).write_text("")
    with pytest.raises(ValueError):
        run(_config(tmp_path, path, bench, ["knn"]))
    assert (
        load_benchmark(
            bench / "targets.tsv", bench / "known.tsv", bench / "ground_truth.tsv"
        ).targets
        == []
    )


def test_selective_release_freezes_validation_threshold():
    from research.evaluation import selective_release

    dev = [(1, [(0.8, True), (0.5, False)])]
    test = [(1, [(0.1, True), (0.9, False)]), (1, [])]
    point = selective_release(dev, test, [0.9])[0]
    assert (point["threshold"], point["observed_precision"], point["coverage"]) == (0.8, 0, 0.5)
    assert point["recall_loss"] == 0.5
    assert selective_release([], test, [0.9])[0]["observed_precision"] is None


def test_method_spec_parsing():
    from research.runner import MethodSpec

    spec = MethodSpec.parse("adaptive+structure-adaptive+generative")
    assert (spec.base, spec.structure, spec.generative, spec.is_policy) == (
        "adaptive",
        "adaptive",
        True,
        True,
    )
    for bad in ("knn+generative", "adaptive+magic", "fixed+structure-fixed+structure-adaptive"):
        with pytest.raises(ValueError):
            MethodSpec.parse(bad)


def test_evidence_arms_report_source_recall_and_eligibility(research_setup):
    from protloom.data.snapshots import Snapshot
    from tests.test_evidence import make_catalog, make_structure_artifact

    root, path, bench_dir, _, _ = research_setup
    snap = Snapshot(path)
    if not (root / "artifacts" / "structure" / "arm-s").exists():
        make_structure_artifact(snap, "arm-s", range(0, 200))
        make_catalog(snap, "arm-g")
    snap.close()
    methods = ["adaptive", "adaptive+structure-adaptive", "adaptive+generative"]
    config = _config(
        root,
        path,
        bench_dir,
        methods,
        structure={"artifact": "arm-s", "weight": 0.5},
        generative_artifact="arm-g",
    )
    config.output = root / "results-arms"
    out = run(config, scorer_factory=lambda: ridge_scorer)
    assert (out / "candidates" / "adaptive+structure-adaptive.tsv").exists()
    report = evaluate_run(out, config)
    channels = report["channels"]
    assert channels["adaptive"]["structure"] == {
        "disabled": sum(channels["adaptive"]["structure"].values())
    }
    assert "available" in channels["adaptive+generative"]["generative"]
    recall = report["source_recall"]["adaptive+structure-adaptive"]
    some = next(v for v in recall.values() if v["_denominator"]["truth_terms"])
    assert "any" in some and 0.0 <= some["any"]["recall_all"] <= 1.0
