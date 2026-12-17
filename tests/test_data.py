import gzip
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import duckdb
import httpx
import numpy as np
import pytest

from protloom.config import MethodConfig
from protloom.data.preparation import (
    download,
    iter_fasta,
    iter_gaf,
    parse_uniprot_header,
)
from protloom.data.snapshots import (
    Snapshot,
    SnapshotError,
    active_snapshot_id,
    prune,
    publish,
    read_manifest,
    rollback,
    verify_checksums,
)
from protloom.data.vectors import InvalidVectorError, VectorIndex, build_index, normalize_vectors
from tests.snapshot_fixture import build_fixture_snapshot, fixture_accession


def test_shared_reference_store_serves_concurrent_lookups(snapshot):
    def read(accession):
        record = snapshot.store.protein_by_identifier(accession)
        assert record is not None and record.accession == accession
        assert len(snapshot.store.sequence(record.protein_id)) == record.length
        return record.accession

    accessions = [fixture_accession(index) for index in range(20, 55)] * 3
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(read, accessions)) == accessions


def test_uniprot_header_parsing():
    rec = parse_uniprot_header(
        ">sp|Q6GZX4|001R_FRG3G Putative transcription factor 001R OS=Frog virus 3 "
        "(isolate Goorha) OX=654924 GN=FV3-001R PE=4 SV=1"
    )
    assert (rec.accession, rec.entry_name, rec.reviewed) == ("Q6GZX4", "001R_FRG3G", True)
    assert rec.organism == "Frog virus 3 (isolate Goorha)"
    assert (rec.taxon_id, rec.gene) == (654924, "FV3-001R")
    no_gene = parse_uniprot_header(
        ">sp|P0DTC2|SPIKE_SARS2 Spike glycoprotein OS=SARS-CoV-2 OX=2697049 PE=1 SV=1"
    )
    assert no_gene.gene is None and no_gene.protein_name == "Spike glycoprotein"
    with pytest.raises(ValueError):
        parse_uniprot_header(">gi|12345|something")


def test_gaf_parsing_keeps_not_and_filters(tmp_path):
    path = tmp_path / "a.gaf.gz"
    with gzip.open(path, "wt") as handle:
        handle.write("!gaf-version: 2.2\n")
        handle.write(
            "\t".join(
                [
                    "UniProtKB",
                    "P1",
                    "s",
                    "NOT|enables",
                    "GO:0000001",
                    "PMID:1",
                    "IDA",
                    "",
                    "F",
                    "",
                    "",
                    "protein",
                    "taxon:1",
                    "20200101",
                    "UniProt",
                    "",
                    "UniProtKB:P1-2",
                ]
            )
            + "\n"
        )
        handle.write(
            "\t".join(
                [
                    "UniProtKB",
                    "P2",
                    "s",
                    "enables",
                    "GO:0000002",
                    "PMID:2",
                    "IEA",
                    "",
                    "F",
                    "",
                    "",
                    "protein",
                    "taxon:1",
                    "20200101",
                    "UniProt",
                ]
            )
            + "\n"
        )
        handle.write(
            "\t".join(
                [
                    "RNAcentral",
                    "P1",
                    "s",
                    "enables",
                    "GO:0000003",
                    "PMID:3",
                    "IDA",
                    "",
                    "F",
                    "",
                    "",
                    "rna",
                    "taxon:1",
                    "20200101",
                    "X",
                ]
            )
            + "\n"
        )
    rows = list(iter_gaf(path, {"P1"}))
    assert len(rows) == 1
    assert rows[0].negated and rows[0].relation == "enables"
    assert rows[0].gene_product_form == "UniProtKB:P1-2"


def test_fixture_build_report_and_manifest(snapshot):
    m = snapshot.manifest
    assert m.kind == "synthetic_fixture"
    assert m.validation["status"] == "passed"
    assert m.counts["invalid_vectors"] == 1  # NaN vector rejected
    assert m.counts["proteins_with_vectors"] == m.counts["proteins"] - 2  # + one missing
    assert m.counts["unmapped_go_ids"] == 1  # consider-only obsolete term is not guessed
    assert 0 < m.coverage["embedding"] < 1
    verify_checksums(snapshot.path, m)
    assert snapshot.vectors.dim == 1024
    assert len(snapshot.vectors) == m.counts["proteins_with_vectors"]


def test_fixture_annotation_semantics(snapshot):
    store = snapshot.store
    by_acc = {
        fixture_accession(i): store.protein_by_identifier(fixture_accession(i))
        for i in (5, 6, 8, 9)
    }
    anns = {acc: store.annotations([rec.protein_id]) for acc, rec in by_acc.items()}
    assert any(a.negated and not a.policy_positive for a in anns[fixture_accession(5)])
    # obsolete term with a single replacement is mapped, not dropped
    assert any(a.go_id != "GO:9990001" for a in anns[fixture_accession(6)])
    assert all(
        not a.policy_positive
        for a in anns[fixture_accession(8)]
        if a.relation == "colocalizes_with"
    )
    assert all(not a.policy_positive for a in anns[fixture_accession(9)] if a.evidence_code == "ND")


def test_label_matrices_are_closed_under_propagation(snapshot):
    labels = snapshot.labels
    ontology = snapshot.ontology
    for row in range(0, len(snapshot.vectors), 37):
        direct = {str(snapshot.term_ids[c]) for c in labels.direct[row].indices}
        propagated = {str(snapshot.term_ids[c]) for c in labels.propagated[row].indices}
        assert propagated == ontology.closure(direct)


def test_duckdb_is_read_only(snapshot):
    with pytest.raises(duckdb.Error):
        snapshot.store._con.execute("DELETE FROM proteins")


def test_alias_lookup_and_identical_sequences(snapshot):
    rec0 = snapshot.store.protein_by_identifier(fixture_accession(0))
    rec1 = snapshot.store.protein_by_identifier("syn1_fixtr")
    assert rec1 is not None and rec1.accession == fixture_accession(1)
    assert rec0.sequence_sha256 == rec1.sequence_sha256
    assert sorted(snapshot.rows_with_sequence(rec0.sequence_sha256)) == sorted(
        [rec0.vector_row, rec1.vector_row]
    )


def test_cosine_search_matches_numpy_and_excludes_rows():
    rng = np.random.default_rng(0)
    vectors = normalize_vectors(rng.normal(size=(50, 1024)))
    index = VectorIndex(build_index(vectors), np.arange(100, 150))
    queries = normalize_vectors(rng.normal(size=(3, 1024)))
    found = index.search(queries, 5)
    brute = np.argsort(-(queries @ vectors.T), axis=1)[:, :5]
    assert np.array_equal(found.rows, brute)
    assert np.allclose(
        found.similarities, np.take_along_axis(queries @ vectors.T, brute, 1), atol=1e-5
    )
    excluded = index.search(queries[:1], 5, [{int(brute[0, 0]), int(brute[0, 1])}])
    assert np.array_equal(excluded.rows[0], np.argsort(-(queries[0] @ vectors.T))[2:7])
    with pytest.raises(InvalidVectorError):
        VectorIndex(build_index(vectors), np.arange(10))


@pytest.mark.parametrize("bad", [np.zeros(1024), np.full(1024, np.nan), np.ones(512)])
def test_invalid_vectors_rejected(bad):
    with pytest.raises(InvalidVectorError):
        normalize_vectors(bad)


def test_snapshots_are_immutable(reference_root):
    with pytest.raises(SnapshotError):
        build_fixture_snapshot(reference_root, "synthetic-fixture")


def test_failed_build_leaves_no_partial_snapshot_and_pointer_unchanged(reference_root, monkeypatch):
    import protloom.data.preparation as prep

    before = active_snapshot_id(reference_root)

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(prep, "_write_duckdb", boom)
    with pytest.raises(OSError):
        build_fixture_snapshot(reference_root, "interrupted")
    assert not (reference_root / "snapshots" / "interrupted").exists()
    assert not (reference_root / "snapshots" / ".staging-interrupted").exists()
    assert active_snapshot_id(reference_root) == before


def test_publish_rollback_prune_and_pinned_readers(tmp_path):
    root = tmp_path / "ref"
    build_fixture_snapshot(root, "snap-a", MethodConfig())
    shutil.copytree(root / "snapshots" / "snap-a", root / "snapshots" / "snap-b")
    manifest_path = root / "snapshots" / "snap-b" / "manifest.json"
    data = json.loads(manifest_path.read_text())
    data["snapshot_id"], data["created_at"] = "snap-b", "2099-01-01T00:00:00+00:00"
    manifest_path.write_text(json.dumps(data))

    publish(root, "snap-a")
    reader = Snapshot(root / "snapshots" / active_snapshot_id(root))
    publish(root, "snap-b")
    assert active_snapshot_id(root) == "snap-b"
    assert reader.id == "snap-a"  # a request keeps its pinned snapshot
    assert rollback(root) == "snap-a"
    assert active_snapshot_id(root) == "snap-a"
    reader.close()
    with pytest.raises(SnapshotError):
        prune(root, keep=1)
    assert prune(root, keep=2) == []


def test_publish_refuses_research_tampered_or_failed(tmp_path):
    root = tmp_path / "ref"
    build_fixture_snapshot(root, "research-x", MethodConfig(), kind="research")
    with pytest.raises(SnapshotError):
        publish(root, "research-x")
    build_fixture_snapshot(root, "tampered", MethodConfig())
    (root / "snapshots" / "tampered" / "term_ids.npy").write_bytes(b"corrupt")
    with pytest.raises(SnapshotError):
        publish(root, "tampered")
    assert active_snapshot_id(root) is None
    manifest = read_manifest(root / "snapshots" / "research-x")
    assert manifest.kind == "research"


def test_research_cutoff_excludes_future_annotations(tmp_path):
    root = tmp_path / "ref"
    path, _ = build_fixture_snapshot(
        root, "cut", MethodConfig(), cutoff="2016-01-01", kind="research"
    )
    con = duckdb.connect(str(path / "biology.duckdb"), read_only=True)
    latest = con.execute("SELECT max(annotation_date) FROM annotations").fetchone()[0]
    con.close()
    assert latest <= "20160101"


def test_download_refuses_non_allowlisted_urls(tmp_path):
    for url in ("http://ftp.uniprot.org/x", "https://example.com/x", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            download(url, tmp_path / "x")


@pytest.mark.parametrize("verified_partial", [False, True])
def test_download_checks_partial_when_range_is_unsatisfiable(
    tmp_path, monkeypatch, verified_partial
):
    dest = tmp_path / "reference.gz"
    partial = dest.with_suffix(".gz.part")
    body = b"current"
    partial.write_bytes(body if verified_partial else b"older and larger")
    offset = partial.stat().st_size
    ranges = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested_range = request.headers.get("Range")
        ranges.append(requested_range)
        if requested_range:
            return httpx.Response(416, headers={"Content-Range": f"bytes */{len(body)}"})
        return httpx.Response(200, content=body)

    expected = hashlib.sha256(body).hexdigest()
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        digest = download(
            "https://ftp.uniprot.org/reference.gz", dest, expected if verified_partial else None
        )
    assert digest == expected
    assert ranges == ([f"bytes={offset}-"] if verified_partial else [f"bytes={offset}-", None])
    assert dest.read_bytes() == body
    assert not partial.exists()


def test_fasta_iterator_handles_wrapped_sequences(tmp_path):
    path = tmp_path / "x.fasta"
    path.write_text(
        ">sp|P12345|A_B Name OS=Org OX=1 PE=1 SV=1\nMKV\nLLA\n"
        ">tr|Q12345|C_D Name2 OS=Org OX=1 PE=1 SV=1\nMMM\n"
    )
    records = list(iter_fasta(path))
    assert [r.sequence for r in records] == ["MKVLLA", "MMM"]
    assert [r.reviewed for r in records] == [True, False]


def test_build_fails_clearly_when_no_annotations_match(tmp_path):
    from protloom.data.preparation import SourceFiles, build_snapshot
    from tests.snapshot_fixture import FIXTURE_ENCODER, write_fixture_sources

    sources = write_fixture_sources(tmp_path / "src")
    with gzip.open(sources.gaf[0], "rt") as handle:
        lines = handle.read().replace("UniProtKB\t", "SGD\t")
    with gzip.open(sources.gaf[0], "wt") as handle:
        handle.write(lines)
    from protloom.data.preparation import H5Embeddings

    h5 = H5Embeddings(tmp_path / "src" / "per-protein.h5")
    with pytest.raises(SnapshotError, match="No GAF annotations matched"):
        build_snapshot(
            tmp_path / "ref",
            "x",
            "real_subset",
            SourceFiles(fasta=sources.fasta, gaf=sources.gaf, obo=sources.obo),
            lambda recs: h5.load(r.accession for r in recs),
            FIXTURE_ENCODER,
            MethodConfig(),
        )
    assert not (tmp_path / "ref" / "snapshots" / "x").exists()


def test_download_sources_reuses_unchanged_files(tmp_path, monkeypatch):
    import protloom.data.preparation as prep

    calls = []

    def fake_download(url, dest, expected_sha256=None, retries=3):
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(url)
        return prep.sha256_file(dest)

    monkeypatch.setattr(prep, "download", fake_download)
    prep.download_sources(tmp_path, "yeast")
    first = len(calls)
    prep.download_sources(tmp_path, "yeast")
    assert len(calls) == first  # nothing re-downloaded
    record = json.loads((tmp_path / "sources.json").read_text())
    assert any("goa_yeast.gaf.gz" in f["url"] for f in record["files"])


def test_swissprot_recipe_keeps_whole_goa_and_pinned_model_organism_files(tmp_path, monkeypatch):
    from protloom.data import preparation as prep

    def download(url, dest):
        dest.write_text("UniProt Release 2026_04" if dest.name == "reldate.txt" else url)
        return prep.sha256_file(dest)

    monkeypatch.setattr(prep, "download", download)
    prep.download_sources(tmp_path, "swissprot", go_release="2026-08-05")
    sources = prep.SourceFiles.from_download(tmp_path)
    assert sources.uniprot_release == "2026_04"
    assert len(sources.gaf) == 1 + len(prep.MODEL_ORGANISM_GAFS)
    urls = {record.name: record.url for record in sources.records}
    assert urls["gaf"] == prep.GOA_UNIPROT
    assert urls["gaf_mouse"] == (
        "https://release.geneontology.org/2026-08-05/annotations/gaf/MOUSE-uniprot.gaf.gz"
    )
    assert urls["obo"].endswith("/2026-08-05/ontology/go-basic.obo")
