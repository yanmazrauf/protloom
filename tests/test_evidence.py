"""Multi-evidence boundary (addendum v1.2): default-off regression, optional channels,
fail-closed behavior and leakage/missingness semantics."""

import json
from pathlib import Path

import numpy as np
import pytest

from protloom.config import MethodConfig, SelectionPolicy
from protloom.data.artifacts import (
    ELIGIBILITY_POLICY_VERSION,
    ArtifactError,
    ArtifactManifest,
    build_generative_catalog,
    build_structure_artifact,
    eligible_generative_term,
    load_generative_catalog,
    load_structure_evidence,
    parse_afdb_pdb,
)
from protloom.data.snapshots import Snapshot
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.ontology import Aspect
from protloom.schemas import CandidateOrigin, ChannelStatus
from tests.conftest import reference_query, ridge_scorer

GOLDEN = Path(__file__).parent / "fixtures" / "golden_default_path.json"
ORIGINAL_CONTEXT_KEYS = {
    "policy",
    "budget",
    "rows",
    "positives",
    "negatives",
    "pool_rows",
    "knowledge_scalar",
    "similarity_scalar",
    "knowledge_category",
    "candidates",
    "unsupported_candidates",
    "shortages",
}


def _predict(snapshot, method, row, with_known, policy, **kwargs):
    vector, sequence, accession = reference_query(snapshot, row)
    known = (
        [KnownTerm(str(snapshot.term_ids[c]), 1.0) for c in snapshot.labels.direct[row].indices][:3]
        if with_known
        else []
    )
    engine = Engine(
        snapshot, method, ridge_scorer, generative_allowed=kwargs.pop("generative_allowed", False)
    )
    return engine.predict(
        EngineQuery(
            vector=vector, sequence=sequence, accession=accession, known=known, limit=None, **kwargs
        ),
        policy,
    )


def test_default_off_path_reproduces_pre_evidence_outputs(snapshot, method):
    golden = json.loads(GOLDEN.read_text())
    for row, with_known in ((30, False), (57, True), (200, True)):
        accession = reference_query(snapshot, row)[2]
        for policy in SelectionPolicy:
            result = _predict(snapshot, method, row, with_known, policy)
            expected = golden[f"{accession}|{policy.value}"]
            for aspect, exp in zip(result.aspects, expected, strict=True):
                assert aspect.outcome.value == exp["outcome"]
                if exp["context"]:
                    got = aspect.context.model_dump(mode="json")
                    assert {k: got[k] for k in ORIGINAL_CONTEXT_KEYS} == {
                        k: exp["context"][k] for k in ORIGINAL_CONTEXT_KEYS
                    }
                got_preds = [
                    [p.go_id, round(p.score, 6), sorted(o.value for o in p.evidence.origins)]
                    for p in aspect.predictions
                ]
                # Native BLAS can round the sixth decimal differently across hosts.
                # Only terms tied in the recorded ranking may exchange positions.
                expected_rows = exp["predictions"]
                assert len(got_preds) == len(expected_rows)
                by_id = {g: (s, origins) for g, s, origins in expected_rows}
                assert {g for g, _, _ in got_preds} == set(by_id)
                for (g, score, origins), (_, rank_score, _) in zip(
                    got_preds, expected_rows, strict=True
                ):
                    old_score, old_origins = by_id[g]
                    assert old_score == rank_score and origins == old_origins
                    assert score == pytest.approx(old_score, abs=1.000001e-6, rel=0)
            assert result.effective_mode == "standard"
            statuses = {c.source: c.status for c in result.channels}
            assert statuses == {
                CandidateOrigin.STRUCTURE: ChannelStatus.DISABLED,
                CandidateOrigin.GENERATIVE: ChannelStatus.DISABLED,
            }


# ------------------------------------------------------------------ fixtures (synthetic)

THREE = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}


def _pdb(sequence: str, plddt: float = 85.0) -> str:
    res = [THREE[a] for a in sequence]
    lines = [
        f"SEQRES {i // 13 + 1:>3} A {len(res):>4}  " + " ".join(res[i : i + 13])
        for i in range(0, len(res), 13)
    ]
    lines += [
        f"ATOM  {i + 1:>5}  CA  {r} A{i + 1:>4}    {0.0:8.3f}{0.0:8.3f}{0.0:8.3f}"
        f"{1.0:6.2f}{plddt:6.2f}           C"
        for i, r in enumerate(res)
    ]
    return "\n".join(lines) + "\nEND\n"


def make_structure_artifact(
    snapshot: Snapshot, version: str, rows: range, mismatch_row: int | None = None
) -> Path:
    """SYNTHETIC test artifact: AFDB-format models + a Foldseek-format TSV in which
    proteins of the same fixture family are structural neighbors."""
    import gzip

    root = snapshot.path.parent.parent
    work = root / f"structure-src-{version}"
    models = work / "models"
    models.mkdir(parents=True, exist_ok=True)
    records = snapshot.store.proteins_by_rows(list(rows))
    stems = {}
    for row in rows:
        rec = records[row]
        seq = snapshot.store.sequence(rec.protein_id)
        if row == mismatch_row:
            seq = "W" + seq[1:]
        stem = f"AF-{rec.accession}-F1-model_v4"
        stems[row] = stem
        with gzip.open(models / f"{stem}.pdb.gz", "wt") as handle:
            handle.write(_pdb("".join(a if a in THREE else "A" for a in seq)))
    lines = []
    for a in rows:
        for b in rows:
            if a == b:
                lines.append(f"{stems[a]}\t{stems[b]}\t1\t1.01\t1\t1\t0")
                continue
            fam_a, fam_b = int(records[a].accession[3:]) // 20, int(records[b].accession[3:]) // 20
            prob, tm = (0.95, 0.8) if fam_a == fam_b else (0.2, 0.3)
            if (a, b) == (30, 31):
                tm = 1.002  # observed for distinct proteins in a real Foldseek run
            lines.append(f"{stems[a]}\t{stems[b]}.pdb.gz\t{prob}\t{tm}\t0.9\t0.9\t1e-5")
    tsv = work / "aln.tsv"
    tsv.write_text("\n".join(lines) + "\n")
    hashes = {records[r].accession: records[r].sequence_sha256 for r in rows}
    return build_structure_artifact(
        root,
        version,
        models,
        tsv,
        sources=[{"name": "synthetic-test"}],
        foldseek_version="synthetic",
        expected_hashes=hashes,
        cutoff=snapshot.manifest.cutoff,
    )


def structure_method(version: str, weight: float = 0.0, integration: str = "fixed"):
    return MethodConfig.model_validate(
        {
            "structure": {
                "enabled": True,
                "artifact": version,
                "weight": weight,
                "integration": integration,
            }
        }
    )


# ------------------------------------------------------------------ structure


def test_afdb_pdb_parsing():
    seq, plddt = parse_afdb_pdb(_pdb("MKVLA", 70.0))
    assert seq == "MKVLA" and plddt == pytest.approx(70.0)
    with pytest.raises(ArtifactError):
        parse_afdb_pdb("ATOM      1  CA  ALA A   1\n")


def test_structure_artifact_validation_and_mapping(snapshot):
    path = make_structure_artifact(snapshot, "s-map", range(20, 60), mismatch_row=25)
    manifest = ArtifactManifest.model_validate_json((path / "manifest.json").read_text())
    assert manifest.counts["skipped_sequence_mismatch"] == 1  # never mapped to a protein
    evidence = load_structure_evidence(
        snapshot, "s-map", min_probability=0.5, min_alignment_tm=0.5, min_coverage=0.5
    )
    assert 25 not in evidence.covered_rows and 30 in evidence.covered_rows
    rows, scores = evidence.for_row(30, frozenset(), 50)
    assert rows[0] == 31 and scores[0] == pytest.approx(0.95)
    assert np.all(scores[1:] == pytest.approx(0.95 * 0.8))
    assert all(20 <= r < 40 for r in rows)  # same family only (low-quality hits filtered)
    assert evidence.dropped["below_threshold"] > 0
    with pytest.raises(ArtifactError):
        make_structure_artifact(snapshot, "s-map", range(20, 30))  # immutable


def test_structure_checksum_mismatch_makes_channel_unavailable(snapshot):
    path = make_structure_artifact(snapshot, "s-corrupt", range(40, 50))
    (path / "structures.json").write_text("[]")
    result = _predict(snapshot, structure_method("s-corrupt"), 42, False, SelectionPolicy.ADAPTIVE)
    report = {c.source: c for c in result.channels}[CandidateOrigin.STRUCTURE]
    assert report.status == ChannelStatus.UNAVAILABLE
    baseline = _predict(snapshot, MethodConfig(), 42, False, SelectionPolicy.ADAPTIVE)
    assert [p.go_id for a in result.aspects for p in a.predictions] == [
        p.go_id for a in baseline.aspects for p in a.predictions
    ]  # standard fallback


def test_structure_channel_contributes_bounded_deduplicated_candidates(snapshot):
    make_structure_artifact(snapshot, "s-main", range(60, 100))
    method = structure_method("s-main")
    result = _predict(snapshot, method, 70, True, SelectionPolicy.ADAPTIVE)
    report = {c.source: c for c in result.channels}[CandidateOrigin.STRUCTURE]
    assert report.status == ChannelStatus.AVAILABLE and report.candidates > 0
    for aspect in result.aspects:
        go_ids = [p.go_id for p in aspect.predictions]
        assert len(go_ids) == len(set(go_ids))
        assert len(go_ids) <= method.candidates.max_per_aspect
        for p in aspect.predictions:
            extra = [e for e in p.evidence.additional if e.source == CandidateOrigin.STRUCTURE]
            if CandidateOrigin.STRUCTURE in p.evidence.origins:
                assert extra and extra[0].support and not extra[0].experimental
    again = _predict(snapshot, method, 70, True, SelectionPolicy.ADAPTIVE)
    assert [(p.go_id, p.score) for a in result.aspects for p in a.predictions] == [
        (p.go_id, p.score) for a in again.aspects for p in a.predictions
    ]  # deterministic


def test_query_without_structure_falls_back_to_standard(snapshot):
    make_structure_artifact(snapshot, "s-partial", range(100, 140))
    method = structure_method("s-partial", weight=0.5)
    result = _predict(snapshot, method, 300, False, SelectionPolicy.ADAPTIVE)
    report = {c.source: c for c in result.channels}[CandidateOrigin.STRUCTURE]
    assert report.status == ChannelStatus.UNAVAILABLE and "query" in report.reason
    baseline = _predict(snapshot, MethodConfig(), 300, False, SelectionPolicy.ADAPTIVE)
    assert [(p.go_id, p.score) for a in result.aspects for p in a.predictions] == [
        (p.go_id, p.score) for a in baseline.aspects for p in a.predictions
    ]


def test_structure_weight_blend_fixed_vs_adaptive(snapshot):
    make_structure_artifact(snapshot, "s-blend", range(140, 180))
    vector, sequence, accession = reference_query(snapshot, 150)
    query = EngineQuery(
        vector=vector, sequence=sequence, accession=accession, aspects=[Aspect.MF], limit=None
    )
    zero = Engine(snapshot, structure_method("s-blend", 0.0), ridge_scorer)
    fixed = Engine(snapshot, structure_method("s-blend", 0.6), ridge_scorer)
    adaptive = Engine(snapshot, structure_method("s-blend", 0.6, "adaptive"), ridge_scorer)
    state = fixed.request_state(query)
    assert zero.structure_weight(zero.request_state(query)) == 0.0
    assert fixed.structure_weight(state) == pytest.approx(0.6)
    assert adaptive.structure_weight(adaptive.request_state(query)) == pytest.approx(
        0.6 * 0.95 * 0.8
    )
    from protloom.engine.candidates import generate_candidates
    from protloom.engine.context import select_context
    from protloom.engine.context_pool import build_pools

    cands = generate_candidates(state, Aspect.MF).candidates
    pool = build_pools(state, Aspect.MF, cands)
    plain = select_context(
        state,
        Aspect.MF,
        cands,
        pool,
        SelectionPolicy.ADAPTIVE,
        0.0,
        0.5,
        state.knowledge.category(Aspect.MF),
    )
    blended = select_context(
        state,
        Aspect.MF,
        cands,
        pool,
        SelectionPolicy.ADAPTIVE,
        0.0,
        0.5,
        state.knowledge.category(Aspect.MF),
        structure_weight=0.6,
    )
    assert len(plain.y) == len(blended.y)  # same budget
    structural = set(state.structure_scores())
    share = lambda sel: np.isin(sel.rows, list(structural)).mean()  # noqa: E731
    assert share(blended) >= share(plain)


def test_structure_evidence_never_changes_features_of_a_row(snapshot):
    """Structure affects candidates and selection only; X for a given row is unchanged."""
    from protloom.engine.features import compute_pair_inputs, pair_features

    make_structure_artifact(snapshot, "s-feat", range(180, 220))
    vector, sequence, accession = reference_query(snapshot, 190)
    query = EngineQuery(vector=vector, sequence=sequence, accession=accession)
    rows, cols = (
        np.array([185, 200]),
        np.array(
            [
                snapshot.term_col[str(snapshot.term_ids[c])]
                for c in snapshot.labels.direct[185].indices[:1]
            ]
            * 2
        ),
    )
    feats = []
    for method in (MethodConfig(), structure_method("s-feat", 0.6)):
        state = Engine(snapshot, method, ridge_scorer).request_state(query)
        vis = [
            state.reference_visible(int(r), int(c), Aspect.MF, state.knowledge.category(Aspect.MF))
            for r, c in zip(rows, cols, strict=True)
        ]
        feats.append(pair_features(compute_pair_inputs(state, Aspect.MF, rows, cols, vis)))
    assert np.allclose(feats[0], feats[1], equal_nan=True)


# ------------------------------------------------------------------ generative


def make_catalog(snapshot: Snapshot, version: str, encoder: str | None = None) -> Path:
    """SYNTHETIC test catalog: noisy copies of fixture prototypes for some MF/BP terms."""
    rng = np.random.default_rng(1)
    protos = snapshot.prototypes
    pairs = []
    for i, col in enumerate(protos.term_index[:12]):
        vec = protos.sums[i] / np.linalg.norm(protos.sums[i]) + rng.normal(scale=0.01, size=1024)
        pairs.append((str(snapshot.term_ids[col]), vec))
    return build_generative_catalog(
        snapshot.path.parent.parent,
        version,
        pairs,
        snapshot.ontology,
        encoder_fingerprint=encoder or snapshot.manifest.encoder.fingerprint,
        sources=[{"name": "synthetic-test"}],
        license_note="synthetic test data",
        go_release=snapshot.ontology.data_version,
        cutoff=snapshot.manifest.cutoff,
        reviewed_terms=frozenset(t for t, _ in pairs),
        evidence_policy=snapshot.manifest.evidence_policy,
    )


def test_generative_requires_request_capability_and_artifact(snapshot):
    make_catalog(snapshot, "g-ok")
    method = MethodConfig.model_validate({"generative": {"artifact": "g-ok"}})
    off = _predict(snapshot, method, 30, False, SelectionPolicy.ADAPTIVE)
    denied = _predict(
        snapshot, method, 30, False, SelectionPolicy.ADAPTIVE, generative_enrichment=True
    )
    no_artifact = _predict(
        snapshot,
        MethodConfig(),
        30,
        False,
        SelectionPolicy.ADAPTIVE,
        generative_enrichment=True,
        generative_allowed=True,
    )
    on = _predict(
        snapshot,
        method,
        30,
        False,
        SelectionPolicy.ADAPTIVE,
        generative_enrichment=True,
        generative_allowed=True,
    )

    def gen(result):
        return {c.source: c for c in result.channels}[CandidateOrigin.GENERATIVE]

    assert gen(off).status == ChannelStatus.DISABLED and off.effective_mode == "standard"
    assert gen(denied).status == ChannelStatus.DISABLED and "deployment" in gen(denied).reason
    assert gen(no_artifact).status == ChannelStatus.UNAVAILABLE
    assert [(p.go_id, p.score) for a in denied.aspects for p in a.predictions] == [
        (p.go_id, p.score) for a in off.aspects for p in a.predictions
    ]
    assert (
        gen(on).status == ChannelStatus.AVAILABLE and on.effective_mode == "generative_enrichment"
    )
    flagged = [
        e
        for a in on.aspects
        for p in a.predictions
        for e in p.evidence.additional
        if e.source == CandidateOrigin.GENERATIVE
    ]
    assert flagged and all(e.experimental for e in flagged)


def test_generative_evidence_is_never_a_label(snapshot):
    make_catalog(snapshot, "g-labels")
    method = MethodConfig.model_validate({"generative": {"artifact": "g-labels"}})
    vector, sequence, accession = reference_query(snapshot, 30)
    engine = Engine(snapshot, method, ridge_scorer, generative_allowed=True)
    query = EngineQuery(
        vector=vector,
        sequence=sequence,
        accession=accession,
        aspects=[Aspect.MF],
        generative_enrichment=True,
    )
    state = engine.request_state(query)
    prepared = engine.prepare_aspect(state, Aspect.MF, SelectionPolicy.ADAPTIVE)
    from protloom.engine.context import select_context
    from protloom.engine.context_pool import build_pools

    sel = select_context(
        state,
        Aspect.MF,
        prepared.candidates,
        build_pools(state, Aspect.MF, prepared.candidates),
        SelectionPolicy.ADAPTIVE,
        0.0,
        0.5,
        state.knowledge.category(Aspect.MF),
    )
    truth = np.asarray(snapshot.labels.propagated[sel.rows, sel.cols]).ravel()
    assert np.array_equal(sel.y, truth.astype(int))  # positives are natural labels only


@pytest.mark.parametrize("problem", ["encoder", "checksum", "policy", "go_release", "version"])
def test_incompatible_catalog_is_unavailable(snapshot, problem):
    version = f"g-bad-{problem}"
    path = make_catalog(
        snapshot, version, encoder="other-encoder" if problem == "encoder" else None
    )
    if problem == "checksum":
        np.save(path / "vectors.npy", np.ones((12, 1024)))
    if problem == "policy":
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["eligibility_policy"] = "old-policy"
        (path / "manifest.json").write_text(json.dumps(manifest))
    if problem in {"go_release", "version"}:
        manifest_file = path / "manifest.json"
        manifest = json.loads(manifest_file.read_text())
        manifest[problem] = "mismatch"
        manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError):
        load_generative_catalog(snapshot, version)
    method = MethodConfig.model_validate({"generative": {"artifact": version}})
    result = _predict(
        snapshot,
        method,
        30,
        False,
        SelectionPolicy.ADAPTIVE,
        generative_enrichment=True,
        generative_allowed=True,
    )
    report = {c.source: c for c in result.channels}[CandidateOrigin.GENERATIVE]
    assert report.status == ChannelStatus.UNAVAILABLE and result.effective_mode == "standard"


def test_generative_eligibility_fails_closed():
    from protloom.ontology import Ontology

    onto = Ontology.from_lines(
        """[Term]
id: GO:0003674
name: molecular_function
namespace: molecular_function

[Term]
id: GO:0090729
name: toxin activity
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000001
name: some toxin subtype
namespace: molecular_function
is_a: GO:0090729

[Term]
id: GO:0000002
name: benign activity
namespace: molecular_function
is_a: GO:0003674

[Term]
id: GO:0000003
name: obsolete
namespace: molecular_function
is_obsolete: true
""".splitlines()
    )
    assert eligible_generative_term(onto, "GO:0000002")
    assert not eligible_generative_term(onto, "GO:0090729")
    assert not eligible_generative_term(onto, "GO:0000001")  # descendant of excluded root
    assert not eligible_generative_term(onto, "GO:0000003")  # obsolete
    assert not eligible_generative_term(onto, "GO:9999999")  # unknown
    assert ELIGIBILITY_POLICY_VERSION


def test_optional_artifacts_do_not_touch_snapshot_checksums(snapshot):
    from protloom.data.snapshots import verify_checksums

    make_structure_artifact(snapshot, "s-immutable", range(0, 10))
    verify_checksums(snapshot.path, snapshot.manifest)  # artifacts live outside snapshots
    assert not (snapshot.path / "artifacts").exists()


def test_afdb_fetch_accepts_only_exact_full_length_matches(tmp_path):
    import httpx

    from protloom.data.artifacts import fetch_afdb_models
    from protloom.schemas import sequence_sha256

    seqs = {"P11111": "MKVLAGG", "P22222": "MKVLAGW", "P33333": "MAAAAAA"}

    def handler(request):
        url = str(request.url)
        if url.endswith(".pdb"):
            acc = url.split("AF-")[1].split("-")[0]
            return httpx.Response(200, text=_pdb(seqs[acc]))
        acc = url.rsplit("/", 1)[1]
        if acc == "P33333":
            return httpx.Response(404)
        served = seqs[acc] if acc == "P11111" else "MKVLAGG"  # P22222: different sequence
        return httpx.Response(
            200,
            json=[
                {
                    "uniprotAccession": acc,
                    "uniprotStart": 1,
                    "uniprotSequence": served,
                    "pdbUrl": f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v4.pdb",
                }
            ],
        )

    expected = {a: sequence_sha256(s) for a, s in seqs.items()}
    counts = fetch_afdb_models(
        expected, tmp_path, workers=2, transport=httpx.MockTransport(handler)
    )
    assert counts == {"downloaded": 1, "missing": 1, "mismatch": 1, "failed": 0, "cached": 0}
    assert [p.name for p in tmp_path.iterdir()] == ["AF-P11111-F1-model_v4.pdb.gz"]
