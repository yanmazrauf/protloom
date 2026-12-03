"""Optional, versioned evidence artifacts kept beside (not inside) immutable snapshots.

Layout under a reference root::

    artifacts/structure/<version>/manifest.json, hits.npz, structures.json
    artifacts/generative/<version>/manifest.json, vectors.npy, term_ids.npy

Artifacts are keyed by accession + sequence SHA-256 (structures) or GO ID + encoder
fingerprint (generative catalog), so one artifact can serve several snapshots. Loading
validates checksums and compatibility against the pinned snapshot; anything missing,
corrupt or incompatible yields an *unavailable* channel, never a failed analysis or a
negative label.

Structural evidence: precomputed Foldseek hits between AlphaFold DB models of reference
proteins (research preparation in ``deployment/modal_app.py``). Generative evidence: a
pre-approved catalog of per-GO-term vectors derived from vetted published research
artifacts. There is no generation path here.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from protloom.data.snapshots import SNAPSHOT_ID, Snapshot, sha256_file
from protloom.data.vectors import InvalidVectorError, normalize_vectors
from protloom.ontology import Ontology, OntologyError

log = logging.getLogger(__name__)

STRUCTURE_FILES = ("hits.npz", "structures.json")
GENERATIVE_FILES = ("vectors.npy", "term_ids.npy")

#: Functional categories excluded from the generative evidence catalog (and everything
#: they entail): toxins and interspecies interaction (host–pathogen, virulence). The
#: channel is for benign annotation research only; unknown terms fail closed.
EXCLUDED_GENERATIVE_ROOTS = frozenset(
    {
        "GO:0090729",  # toxin activity
        "GO:0044419",  # biological process involved in interspecies interaction
    }
)
ELIGIBILITY_POLICY_VERSION = "generative-eligibility-v2"

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "SEC": "U",
    "PYL": "O",
    "UNK": "X",
    "ASX": "B",
    "GLX": "Z",
}


class ArtifactError(RuntimeError):
    pass


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    version: str
    created_at: str
    sources: list[dict[str, str]] = Field(default_factory=list)
    license: str
    files: dict[str, str] = Field(description="file -> sha256")
    encoder_fingerprint: str | None = None
    go_release: str | None = None
    cutoff: str | None = None
    eligibility_policy: str | None = None
    approved_for_product: bool = False
    parameters: dict[str, str] = Field(default_factory=dict)
    counts: dict[str, int] = Field(default_factory=dict)


def artifact_dir(root: Path, kind: str, version: str) -> Path:
    if not SNAPSHOT_ID.fullmatch(version):
        raise ArtifactError(f"Invalid artifact version {version!r}")
    return root / "artifacts" / kind / version


def _load_manifest(path: Path, kind: str, files: tuple[str, ...]) -> ArtifactManifest:
    manifest = ArtifactManifest.model_validate_json(
        (path / "manifest.json").read_text(encoding="utf-8")
    )
    if manifest.version != path.name or not manifest.sources or not manifest.license.strip():
        raise ArtifactError("Missing or mismatched artifact provenance")
    if manifest.kind != kind:
        raise ArtifactError(f"Expected a {kind} artifact, found {manifest.kind}")
    for name in files:
        expected = manifest.files.get(name)
        if expected is None or not (path / name).is_file():
            raise ArtifactError(f"Artifact file missing: {name}")
        if sha256_file(path / name) != expected:
            raise ArtifactError(f"Artifact checksum mismatch: {name}")
    return manifest


# --------------------------------------------------------------------------- structure


@dataclass
class StructureEvidence:
    """Validated structural neighbors in the coordinates of one snapshot."""

    version: str
    manifest: ArtifactManifest
    neighbors: dict[int, tuple[np.ndarray, np.ndarray]]  # row -> (target rows, scores)
    covered_rows: frozenset[int]
    dropped: dict[str, int] = field(default_factory=dict)

    def for_row(
        self, row: int, exclude: frozenset[int], limit: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rows, scores = self.neighbors.get(row, (np.zeros(0, np.int64), np.zeros(0)))
        keep = np.asarray([int(r) not in exclude for r in rows], dtype=bool)
        return rows[keep][:limit], scores[keep][:limit]


def _check_scope(snapshot: Snapshot, manifest: ArtifactManifest, retrospective: bool) -> None:
    if (
        snapshot.manifest.kind in {"production", "real_subset"}
        and not manifest.approved_for_product
    ):
        raise ArtifactError("Artifact has no product approval")
    if (
        snapshot.manifest.cutoff
        and not retrospective
        and (
            not manifest.cutoff
            or date.fromisoformat(manifest.cutoff) > date.fromisoformat(snapshot.manifest.cutoff)
        )
    ):
        raise ArtifactError("Evidence is not dated within the historical cutoff")


def load_structure_evidence(
    snapshot: Snapshot,
    version: str,
    *,
    retrospective: bool = False,
    min_probability: float,
    min_alignment_tm: float,
    min_coverage: float,
) -> StructureEvidence:
    """Map an accession-keyed Foldseek artifact onto a snapshot.

    Structures whose model sequence hash differs from the snapshot protein's hash (other
    release, isoform or fragment) are dropped and counted, as are hits below the quality
    thresholds. Score = probability × alignment TM-score, in [0, 1].
    """
    path = artifact_dir(snapshot.path.parent.parent, "structure", version)
    manifest = _load_manifest(path, "structure", STRUCTURE_FILES)
    _check_scope(snapshot, manifest, retrospective)
    structures = json.loads((path / "structures.json").read_text(encoding="utf-8"))
    if not isinstance(structures, list) or not all(
        isinstance(e, dict)
        and isinstance(e.get("accession"), str)
        and isinstance(e.get("sequence_sha256"), str)
        for e in structures
    ):
        raise ArtifactError("Malformed structure identities")
    hashes = snapshot.store.accession_hashes()
    rows_by_acc = {
        rec.accession: rec.vector_row
        for rec in snapshot.store.proteins_by_rows(list(range(len(snapshot.vectors)))).values()
    }
    index_to_row: dict[int, int] = {}
    dropped = {"sequence_mismatch": 0, "not_in_snapshot": 0, "below_threshold": 0}
    for i, entry in enumerate(structures):
        acc = entry["accession"]
        row = rows_by_acc.get(acc)
        if row is None:
            dropped["not_in_snapshot"] += 1
        elif hashes.get(acc) != entry["sequence_sha256"]:
            dropped["sequence_mismatch"] += 1
        else:
            index_to_row[i] = row
    with np.load(path / "hits.npz") as data:
        q, t = data["query"], data["target"]
        prob, tm = data["prob"], data["alntmscore"]
        qcov, tcov = data["qcov"], data["tcov"]
    arrays = (q, t, prob, tm, qcov, tcov)
    if any(a.ndim != 1 or a.shape != q.shape for a in arrays):
        raise ArtifactError("Misaligned structure hit columns")
    if any(a.dtype.kind not in "iu" or np.any((a < 0) | (a >= len(structures))) for a in (q, t)):
        raise ArtifactError("Invalid structure hit index")
    # Foldseek's approximate TM-score can slightly exceed one even for distinct
    # proteins. Accept a 1% overshoot and cap its contribution to similarity.
    nonself = q != t
    if any(
        a.dtype.kind not in "fiu"
        or not np.isfinite(a[nonself]).all()
        or np.any((a[nonself] < 0) | (a[nonself] > upper))
        for a, upper in ((prob, 1.0), (tm, 1.01), (qcov, 1.0), (tcov, 1.0))
    ):
        raise ArtifactError("Invalid structure hit score")
    ok = (
        (prob >= min_probability)
        & (tm >= min_alignment_tm)
        & (np.minimum(qcov, tcov) >= min_coverage)
        & nonself
    )
    dropped["below_threshold"] = int((~ok).sum())
    grouped: dict[int, list[tuple[float, int]]] = {}
    for qi, ti, score in zip(q[ok], t[ok], prob[ok] * np.minimum(tm[ok], 1.0), strict=True):
        qr, tr = index_to_row.get(int(qi)), index_to_row.get(int(ti))
        if qr is None or tr is None or qr == tr:
            continue
        grouped.setdefault(qr, []).append((float(score), tr))
    neighbors = {}
    for row, items in grouped.items():
        best: dict[int, float] = {}
        for score, target in items:
            best[target] = max(score, best.get(target, 0.0))
        ordered = sorted(best.items(), key=lambda x: (-x[1], x[0]))
        neighbors[row] = (
            np.asarray([t for t, _ in ordered], dtype=np.int64),
            np.asarray([s for _, s in ordered], dtype=np.float64),
        )
    return StructureEvidence(
        version, manifest, neighbors, frozenset(index_to_row.values()), dropped
    )


def parse_afdb_pdb(text: str) -> tuple[str, float]:
    """Sequence (from SEQRES) and mean pLDDT (CA B-factors) of an AlphaFold DB PDB file."""
    residues: list[str] = []
    plddt: list[float] = []
    for line in text.splitlines():
        if line.startswith("SEQRES"):
            residues.extend(line[19:].split())
        elif line.startswith("ATOM") and line[12:16].strip() == "CA":
            try:
                plddt.append(float(line[60:66]))
            except ValueError as exc:
                raise ArtifactError("Malformed ATOM record (B-factor/pLDDT)") from exc
    if not residues or not plddt:
        raise ArtifactError("PDB file lacks SEQRES or CA records")
    try:
        sequence = "".join(THREE_TO_ONE[r] for r in residues)
    except KeyError as exc:
        raise ArtifactError(f"Unsupported residue {exc}") from exc
    return sequence, float(np.mean(plddt))


def iter_afdb_models(directory: Path) -> Iterator[tuple[str, int, Path]]:
    """``(accession, model_version, path)`` for single-fragment AFDB PDB models."""
    for path in sorted(directory.glob("AF-*-F1-model_v*.pdb.gz")):
        parts = path.name.split("-")
        if len(parts) >= 4:
            version = int(parts[3].split("_v")[1].split(".")[0])
            yield parts[1], version, path


AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction/{accession}"


def fetch_afdb_models(
    expected: dict[str, str],
    dest: Path,
    *,
    workers: int = 8,
    timeout: float = 30.0,
    transport: object | None = None,
) -> dict[str, int]:
    """Download AlphaFold DB PDB models for accessions whose full-length model sequence
    matches ``expected[accession]`` (sequence SHA-256). Public accessions only.

    Returns counts: downloaded, missing (no AFDB entry), mismatch (sequence/fragment
    differs), failed (network/format). Files are named ``AF-<acc>-F1-model_v<N>.pdb.gz``.
    """
    import re
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from protloom.schemas import sequence_sha256

    dest.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "missing": 0, "mismatch": 0, "failed": 0, "cached": 0}

    def one(client: httpx.Client, accession: str) -> str:
        if any(dest.glob(f"AF-{accession}-F1-model_v*.pdb.gz")):
            return "cached"
        try:
            response = client.get(AFDB_API.format(accession=accession))
            if response.status_code == 404:
                return "missing"
            response.raise_for_status()
            entries = [e for e in response.json() if e.get("uniprotAccession") == accession]
            entry = next((e for e in entries if e.get("uniprotStart") == 1), None)
            if (
                entry is None
                or sequence_sha256(entry.get("uniprotSequence", "")) != expected[accession]
            ):
                return "mismatch"
            url = entry["pdbUrl"]
            if not url.startswith("https://alphafold.ebi.ac.uk/"):
                return "failed"
            pdb = client.get(url)
            pdb.raise_for_status()
            sequence, _ = parse_afdb_pdb(pdb.text)
            if sequence_sha256(sequence) != expected[accession]:
                return "mismatch"
            version = re.search(r"model_v(\d+)", url)
            name = f"AF-{accession}-F1-model_v{version.group(1) if version else 0}.pdb.gz"
            with gzip.open(dest / name, "wt", encoding="utf-8") as handle:
                handle.write(pdb.text)
            return "downloaded"
        except (httpx.HTTPError, ValueError, KeyError, ArtifactError) as exc:
            log.warning("AFDB fetch failed for %s: %s", accession, type(exc).__name__)
            return "failed"

    client_args: dict[str, Any] = {"timeout": timeout, "follow_redirects": True}
    if transport is not None:  # tests inject httpx.MockTransport
        client_args.update(transport=transport, trust_env=False)
    with httpx.Client(**client_args) as client, ThreadPoolExecutor(workers) as pool:
        for outcome in pool.map(lambda a: one(client, a), sorted(expected)):
            counts[outcome] += 1
    return counts


def build_structure_artifact(
    root: Path,
    version: str,
    models_dir: Path,
    foldseek_tsv: Path,
    *,
    sources: list[dict[str, str]],
    foldseek_version: str,
    expected_hashes: dict[str, str] | None = None,
    cutoff: str | None = None,
) -> Path:
    """Assemble a structure artifact from AFDB models and a Foldseek all-vs-all TSV with
    columns ``query,target,prob,alntmscore,qcov,tcov,evalue`` (query/target = file stems).

    Only models whose sequence matches ``expected_hashes`` (when given) are retained.
    """
    from protloom.schemas import sequence_sha256

    out = artifact_dir(root, "structure", version)
    if out.exists():
        raise ArtifactError(f"Artifact {version} already exists; artifacts are immutable")
    staging = out.with_name(f".staging-{version}")
    staging.mkdir(parents=True, exist_ok=True)
    structures: list[dict[str, object]] = []
    index: dict[str, int] = {}
    skipped = 0
    for accession, model_version, path in iter_afdb_models(models_dir):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            sequence, plddt = parse_afdb_pdb(handle.read())
        digest = sequence_sha256(sequence)
        if expected_hashes is not None and expected_hashes.get(accession) != digest:
            skipped += 1
            continue
        index[path.name.removesuffix(".gz").removesuffix(".pdb")] = len(structures)
        structures.append(
            {
                "accession": accession,
                "model_version": model_version,
                "sequence_sha256": digest,
                "mean_plddt": round(plddt, 2),
            }
        )
    columns: dict[str, list[float]] = {
        k: [] for k in ("query", "target", "prob", "alntmscore", "qcov", "tcov")
    }
    for line in foldseek_tsv.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 6:
            continue
        qi = index.get(_stem(fields[0]))
        ti = index.get(_stem(fields[1]))
        if qi is None or ti is None:
            continue
        columns["query"].append(qi)
        columns["target"].append(ti)
        for key, value in zip(("prob", "alntmscore", "qcov", "tcov"), fields[2:6], strict=True):
            columns[key].append(float(value))
    arrays: dict[str, Any] = {
        "query": np.asarray(columns["query"], dtype=np.int32),
        "target": np.asarray(columns["target"], dtype=np.int32),
        **{
            k: np.asarray(columns[k], dtype=np.float32)
            for k in ("prob", "alntmscore", "qcov", "tcov")
        },
    }
    np.savez_compressed(staging / "hits.npz", **arrays)
    (staging / "structures.json").write_text(json.dumps(structures), encoding="utf-8")
    manifest = ArtifactManifest(
        kind="structure",
        version=version,
        cutoff=cutoff,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sources=sources,
        license="AlphaFold DB models: CC BY 4.0; Foldseek (GPLv3) used as an external tool",
        files={name: sha256_file(staging / name) for name in STRUCTURE_FILES},
        parameters={"foldseek_version": foldseek_version, "score": "prob * alntmscore"},
        counts={
            "structures": len(structures),
            "hits": len(columns["query"]),
            "skipped_sequence_mismatch": skipped,
        },
    )
    (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    staging.rename(out)
    return out


def _stem(name: str) -> str:
    base = name.rsplit("/", 1)[-1]
    for suffix in (".gz", ".pdb", ".cif"):
        base = base.removesuffix(suffix)
    return base


# --------------------------------------------------------------------------- generative


def eligible_generative_term(ontology: Ontology, go_id: str) -> bool:
    """Fail-closed eligibility: known, current, and not within an excluded category."""
    try:
        canonical = ontology.canonical(go_id)
    except OntologyError:
        return False
    return canonical == go_id and not (
        (ontology.ancestors(go_id) | {go_id}) & EXCLUDED_GENERATIVE_ROOTS
    )


@dataclass
class GenerativeCatalog:
    """Approved per-term vectors in the snapshot's embedding space."""

    version: str
    manifest: ArtifactManifest
    term_ids: list[str]
    vectors: np.ndarray  # (n, d) L2-normalized
    excluded: int


def load_generative_catalog(
    snapshot: Snapshot, version: str, *, retrospective: bool = False
) -> GenerativeCatalog:
    path = artifact_dir(snapshot.path.parent.parent, "generative", version)
    manifest = _load_manifest(path, "generative", GENERATIVE_FILES)
    _check_scope(snapshot, manifest, retrospective)
    if (
        manifest.go_release != snapshot.ontology.data_version
        or manifest.parameters.get("evidence_policy") != snapshot.manifest.evidence_policy
    ):
        raise ArtifactError("Catalog GO release or evidence policy differs from the snapshot")
    if manifest.encoder_fingerprint != snapshot.manifest.encoder.fingerprint:
        raise ArtifactError("Generative catalog encoder differs from the snapshot encoder")
    if manifest.eligibility_policy != ELIGIBILITY_POLICY_VERSION:
        raise ArtifactError("Generative catalog was not screened with the current policy")
    term_ids = [str(t) for t in np.load(path / "term_ids.npy")]
    try:
        vectors = normalize_vectors(np.load(path / "vectors.npy"), snapshot.vectors.dim)
    except InvalidVectorError as exc:
        raise ArtifactError(f"Invalid generative vectors: {exc}") from exc
    if len(term_ids) != len(set(term_ids)) or len(term_ids) != vectors.shape[0]:
        raise ArtifactError("Generative catalog term/vector count mismatch")
    keep = [i for i, t in enumerate(term_ids) if eligible_generative_term(snapshot.ontology, t)]
    return GenerativeCatalog(
        version,
        manifest,
        [term_ids[i] for i in keep],
        vectors[keep],
        excluded=len(term_ids) - len(keep),
    )


def build_generative_catalog(
    root: Path,
    version: str,
    term_vectors: Iterable[tuple[str, np.ndarray]],
    ontology: Ontology,
    *,
    encoder_fingerprint: str,
    sources: list[dict[str, str]],
    license_note: str,
    evidence_policy: str,
    reviewed_terms: frozenset[str],
    go_release: str | None,
    cutoff: str | None,
) -> Path:
    """Write a screened catalog from vetted per-term vectors (no generation here)."""
    out = artifact_dir(root, "generative", version)
    if out.exists():
        raise ArtifactError(f"Artifact {version} already exists; artifacts are immutable")
    accepted = [
        (t, v)
        for t, v in term_vectors
        if t in reviewed_terms and eligible_generative_term(ontology, t)
    ]
    if not accepted:
        raise ArtifactError("No eligible terms for the generative catalog")
    staging = out.with_name(f".staging-{version}")
    staging.mkdir(parents=True, exist_ok=True)
    np.save(staging / "term_ids.npy", np.asarray([t for t, _ in accepted], dtype="U10"))
    np.save(staging / "vectors.npy", normalize_vectors(np.vstack([v for _, v in accepted])))
    manifest = ArtifactManifest(
        kind="generative",
        version=version,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sources=sources,
        license=license_note,
        files={name: sha256_file(staging / name) for name in GENERATIVE_FILES},
        encoder_fingerprint=encoder_fingerprint,
        go_release=go_release,
        cutoff=cutoff,
        eligibility_policy=ELIGIBILITY_POLICY_VERSION,
        parameters={"evidence_policy": evidence_policy},
        counts={"terms": len(accepted)},
    )
    (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    staging.rename(out)
    return out
