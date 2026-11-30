import gzip
import json

import h5py
import pytest

from protloom.config import MethodConfig
from protloom.data.preparation import PUBLISHED_FINGERPRINT, iter_fasta
from protloom.data.snapshots import Snapshot, SnapshotError, active_snapshot_id, snapshot_path
from protloom.data.sync import apply_update, plan_update, previous_vectors
from protloom.data.synthetic import fixture_accession, write_fixture_sources


@pytest.fixture
def sources(tmp_path):
    directory = tmp_path / "sources"
    write_fixture_sources(directory)
    (directory / "reldate.txt").write_text("UniProt Knowledgebase Release 2026_01 consists of:\n")
    (directory / "sources.json").write_text(
        json.dumps(
            {
                "subset": "fixture",
                "files": [
                    {"name": n, "url": None, "sha256": None, "retrieved_at": None}
                    for n in ("fasta", "gaf", "obo", "embeddings")
                ],
            }
        )
    )
    return directory


def _rewrite_gz(path, transform):
    with gzip.open(path, "rt") as handle:
        lines = handle.read().splitlines()
    with gzip.open(path, "wt") as handle:
        handle.write("\n".join(transform(lines)) + "\n")


def _plan(root, sources):
    snap = Snapshot(snapshot_path(root, active_snapshot_id(root)))
    records = list(iter_fasta(sources / "proteins.fasta.gz"))
    reusable = previous_vectors(snap, PUBLISHED_FINGERPRINT)
    with h5py.File(sources / "per-protein.h5") as handle:
        published = set(handle.keys())
    plan = plan_update(records, snap, reusable, published)
    snap.close()
    return plan


def test_initial_then_no_change_and_annotation_only_update(tmp_path, sources):
    root = tmp_path / "ref"
    _, first = apply_update(root, sources, "p1", MethodConfig(), do_publish=True)
    assert len(first.new) == 400 and not first.unchanged
    assert active_snapshot_id(root) == "p1"

    unchanged = _plan(root, sources)
    assert len(unchanged.unchanged) == 400 and not unchanged.new and not unchanged.retired
    assert unchanged.reusable_embeddings == 398  # identical sequences reuse vectors

    _rewrite_gz(sources / "annotations.gaf.gz", lambda lines: lines[:-200])
    _, plan = apply_update(root, sources, "p2", MethodConfig(), do_publish=True)
    assert not plan.changed_sequence and plan.reusable_embeddings == 398
    p1 = Snapshot(snapshot_path(root, "p1"))
    p2 = Snapshot(snapshot_path(root, "p2"))
    assert p2.manifest.counts["annotations"] < p1.manifest.counts["annotations"]
    assert (
        p2.manifest.counts["proteins_with_vectors"] == p1.manifest.counts["proteins_with_vectors"]
    )
    p1.close()
    p2.close()
    assert json.loads((root / "active_version.json").read_text())["previous"] == "p1"


def test_changed_sequence_and_retired_accession_detected(tmp_path, sources):
    root = tmp_path / "ref"
    apply_update(root, sources, "p1", MethodConfig(), do_publish=True)
    changed, retired = fixture_accession(20), fixture_accession(21)

    def edit(lines):
        out, skip, mutate = [], False, False
        for line in lines:
            if line.startswith(">"):
                skip = f"|{retired}|" in line
                mutate = f"|{changed}|" in line
                if not skip:
                    out.append(line)
                continue
            if skip:
                continue
            out.append(("W" + line[1:]) if mutate else line)
            mutate = False
        return out

    _rewrite_gz(sources / "proteins.fasta.gz", edit)
    with h5py.File(sources / "per-protein.h5", "a") as handle:
        del handle[changed]
    plan = _plan(root, sources)
    assert plan.changed_sequence == [changed]
    assert plan.retired == [retired]
    assert changed in plan.missing_embeddings  # never re-encoded silently


def test_incompatible_encoder_fingerprint_prevents_reuse(tmp_path, sources):
    root = tmp_path / "ref"
    apply_update(root, sources, "p1", MethodConfig(), do_publish=True)
    snap = Snapshot(snapshot_path(root, "p1"))
    assert previous_vectors(snap, "some-other-encoder|cls-pooling") == {}
    assert len(previous_vectors(snap, PUBLISHED_FINGERPRINT)) == 397  # unique sequences
    snap.close()


def test_failed_sync_keeps_previous_active(tmp_path, sources, monkeypatch):
    import protloom.data.preparation as prep

    root = tmp_path / "ref"
    apply_update(root, sources, "p1", MethodConfig(), do_publish=True)

    def broken(*_args, **_kwargs):
        return {"status": "failed", "error": "simulated validation failure"}

    monkeypatch.setattr(prep, "validate_snapshot_dir", broken)
    with pytest.raises(SnapshotError):
        apply_update(root, sources, "p2", MethodConfig(), do_publish=True)
    assert active_snapshot_id(root) == "p1"
    assert not snapshot_path(root, "p2").exists()
