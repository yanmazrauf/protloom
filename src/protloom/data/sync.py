"""Release check, update planning and staged publish for product snapshots.

A weekly *check* compares upstream release identifiers with the active manifest; it does
not rebuild. An *apply* builds a complete new snapshot (reusing compatible embeddings by
exact sequence hash and encoder fingerprint), validates it, and only then moves the
pointer. A failed sync leaves the previous active snapshot untouched.

Usage::

    uv run python -m protloom.data.sync check --root data/reference
    uv run python -m protloom.data.sync plan --root data/reference --sources data/sources
    uv run python -m protloom.data.sync apply --root data/reference --sources data/sources \
        [--publish]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from protloom.config import MethodConfig
from protloom.data.preparation import (
    COMMON_SOURCES,
    PUBLISHED_FINGERPRINT,
    SOURCE_FILES,
    FastaRecord,
    H5Embeddings,
    SourceFiles,
    build_snapshot,
    iter_fasta,
    uniprot_release,
)
from protloom.data.snapshots import (
    EncoderRecord,
    Snapshot,
    SnapshotError,
    SnapshotKind,
    SourceRecord,
    active_snapshot_id,
    publish,
    snapshot_path,
)
from protloom.schemas import sequence_sha256

log = logging.getLogger(__name__)


@dataclass
class ReleaseCheck:
    active_snapshot: str | None
    active_releases: dict[str, str | None]
    upstream_releases: dict[str, str | None]
    update_available: bool
    checked_at: str


def upstream_releases(client: httpx.Client | None = None) -> dict[str, str | None]:
    """Current UniProt release (reldate.txt) and GO release (go-basic.obo data-version)."""
    own = client is None
    client = client or httpx.Client(timeout=20, follow_redirects=True)
    try:
        rel = client.get(COMMON_SOURCES["reldate"])
        rel.raise_for_status()
        uniprot = None
        for line in rel.text.splitlines():
            if "Release" in line:
                uniprot = line.split("Release", 1)[1].split()[0]
                break
        go = None
        with client.stream("GET", COMMON_SOURCES["obo"], headers={"Range": "bytes=0-2047"}) as r:
            r.raise_for_status()
            head = next(r.iter_text(), "")
        for line in head.splitlines():
            if line.startswith("data-version:"):
                go = line.split(":", 1)[1].strip()
        return {"uniprot": uniprot, "go": go}
    finally:
        if own:
            client.close()


def check_release(root: Path, client: httpx.Client | None = None) -> ReleaseCheck:
    active = active_snapshot_id(root)
    current: dict[str, str | None] = {"uniprot": None, "go": None}
    if active:
        snap = Snapshot(snapshot_path(root, active))
        current = {
            "uniprot": snap.manifest.build_parameters.get("uniprot_release"),
            "go": next(
                (s.release for s in snap.manifest.sources if s.name == "go-basic.obo"), None
            ),
        }
        snap.close()
    upstream = upstream_releases(client)
    return ReleaseCheck(
        active_snapshot=active,
        active_releases=current,
        upstream_releases=upstream,
        update_available=any(upstream[k] and upstream[k] != current[k] for k in upstream),
        checked_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


@dataclass
class UpdatePlan:
    unchanged: list[str] = field(default_factory=list)
    changed_sequence: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    retired: list[str] = field(default_factory=list)
    reusable_embeddings: int = 0
    published_embeddings: int = 0
    missing_embeddings: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, int]:
        return {k: (len(v) if isinstance(v, list) else v) for k, v in asdict(self).items()}


def previous_vectors(snapshot: Snapshot | None, fingerprint: str) -> dict[str, np.ndarray]:
    """Vectors of the previous snapshot keyed by sequence hash, only if the encoder
    fingerprint is identical (otherwise the spaces must not be mixed)."""
    if snapshot is None:
        return {}
    if snapshot.manifest.encoder.fingerprint != fingerprint:
        log.warning(
            "previous snapshot encoder %s differs from %s; no embedding reuse",
            snapshot.manifest.encoder.fingerprint,
            fingerprint,
        )
        return {}
    rows = np.arange(len(snapshot.vectors))
    vectors = snapshot.vectors.vectors(rows)
    return {snapshot.row_sequence_hash[r]: vectors[r] for r in rows}


def plan_update(
    records: list[FastaRecord],
    previous: Snapshot | None,
    reusable: Mapping[str, np.ndarray],
    published_accessions: set[str],
) -> UpdatePlan:
    plan = UpdatePlan()
    old = previous.store.accession_hashes() if previous is not None else {}
    for record in records:
        digest = sequence_sha256(record.sequence)
        if record.accession not in old:
            plan.new.append(record.accession)
        elif old[record.accession] != digest:
            plan.changed_sequence.append(record.accession)
        else:
            plan.unchanged.append(record.accession)
        if digest in reusable:
            plan.reusable_embeddings += 1
        elif record.accession in published_accessions:
            plan.published_embeddings += 1
        else:
            plan.missing_embeddings.append(record.accession)
    current = {r.accession for r in records}
    plan.retired = sorted(set(old) - current)
    return plan


def apply_update(
    root: Path,
    sources_dir: Path,
    snapshot_id: str,
    method: MethodConfig,
    *,
    do_publish: bool = False,
    kind: SnapshotKind = "production",
    compatibility: str | None = None,
    cutoff: str | None = None,
) -> tuple[Path, UpdatePlan]:
    """Build a new snapshot from downloaded sources with embedding reuse; optionally
    publish after validation. Missing embeddings are reported (coverage), never invented;
    runtime encoding of new sequences is a separately approved compute step."""
    provenance = json.loads((sources_dir / "sources.json").read_text(encoding="utf-8"))
    release = uniprot_release(sources_dir / SOURCE_FILES["reldate"]) or "unknown"
    active = active_snapshot_id(root)
    previous = Snapshot(snapshot_path(root, active)) if active else None
    try:
        records = list(iter_fasta(sources_dir / SOURCE_FILES["fasta"]))
        reusable = previous_vectors(previous, PUBLISHED_FINGERPRINT)
        h5 = H5Embeddings(sources_dir / SOURCE_FILES["embeddings"])
        published = h5.load(
            r.accession for r in records if sequence_sha256(r.sequence) not in reusable
        )
        plan = plan_update(records, previous, reusable, set(published))

        def embeddings(recs: list[FastaRecord]) -> dict[str, np.ndarray]:
            out = {}
            for r in recs:
                digest = sequence_sha256(r.sequence)
                vec = reusable.get(digest)
                if vec is None:
                    vec = published.get(r.accession)
                if vec is not None:
                    out[r.accession] = vec
            return out

        sources = SourceFiles(
            fasta=sources_dir / SOURCE_FILES["fasta"],
            gaf=[sources_dir / SOURCE_FILES["gaf"]],
            obo=sources_dir / SOURCE_FILES["obo"],
            records=[
                SourceRecord(
                    name=f["name"], url=f["url"], sha256=f["sha256"], retrieved_at=f["retrieved_at"]
                )
                for f in provenance["files"]
            ],
            uniprot_release=release,
        )
        encoder = EncoderRecord(
            name="UniProt per-protein ProtT5-XL-U50 embeddings",
            revision=release,
            fingerprint=PUBLISHED_FINGERPRINT,
            compatibility=compatibility
            or (previous.manifest.encoder.compatibility if previous else None),
        )
        path, _ = build_snapshot(
            root,
            snapshot_id,
            kind,
            sources,
            embeddings,
            encoder,
            method,
            cutoff=cutoff,
        )
    finally:
        if previous is not None:
            previous.close()
    if do_publish:
        publish(root, snapshot_id)
    return path, plan


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="protloom.data.sync",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Compare upstream release IDs with the active snapshot")
    check.add_argument("--root", type=Path, required=True)
    for name in ("plan", "apply"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--sources", type=Path, required=True)
    apply = sub.choices["apply"]
    apply.add_argument("--snapshot-id")
    apply.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.command == "check":
        print(json.dumps(asdict(check_release(args.root)), indent=2))
        return
    if args.command == "plan":
        active = active_snapshot_id(args.root)
        previous = Snapshot(snapshot_path(args.root, active)) if active else None
        records = list(iter_fasta(args.sources / SOURCE_FILES["fasta"]))
        reusable = previous_vectors(previous, PUBLISHED_FINGERPRINT)
        published = H5Embeddings(args.sources / SOURCE_FILES["embeddings"]).load(
            r.accession for r in records
        )
        print(
            json.dumps(plan_update(records, previous, reusable, set(published)).summary(), indent=2)
        )
        return
    snapshot_id = args.snapshot_id or f"production-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    try:
        path, plan = apply_update(
            args.root, args.sources, snapshot_id, MethodConfig(), do_publish=args.publish
        )
    except SnapshotError as exc:
        log.error("sync failed; active snapshot unchanged: %s", exc)
        raise SystemExit(1) from exc
    print(json.dumps({"snapshot": str(path), **plan.summary()}, indent=2))


if __name__ == "__main__":
    main()
