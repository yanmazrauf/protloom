"""Build and validate immutable reference snapshots from official source files.

Sources: reviewed UniProtKB/Swiss-Prot FASTA, GO annotation files (GAF 2.x), the
``go-basic.obo`` ontology and published per-protein ProtT5 embeddings (UniProt HDF5).

Usage (developer commands)::

    uv run python -m protloom.data.preparation download --dest data/sources --subset yeast
    uv run python -m protloom.data.preparation files --root data/reference --sources data/sources
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import re
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import IO
from urllib.parse import urlparse

import duckdb
import faiss
import h5py
import httpx
import numpy as np
import scipy.sparse as sp

from protloom.config import FEATURE_VERSION, MethodConfig
from protloom.data.prototypes import build_prototypes
from protloom.data.reference import INDEX_SQL, SCHEMA_SQL
from protloom.data.snapshots import (
    ARTIFACTS,
    Calibration,
    EncoderRecord,
    LabelMatrices,
    Manifest,
    SnapshotError,
    SnapshotKind,
    SourceRecord,
    publish,
    save_labels,
    sha256_file,
    snapshot_path,
    snapshots_dir,
)
from protloom.data.vectors import (
    EMBEDDING_DIM,
    InvalidVectorError,
    VectorIndex,
    build_index,
    normalize_vectors,
)
from protloom.engine.features import fit_pca, protein_descriptors
from protloom.ontology import Aspect, Ontology, OntologyError, evidence_group, is_policy_positive
from protloom.schemas import normalize_sequence, sequence_sha256

log = logging.getLogger(__name__)

ALLOWED_HOSTS = frozenset(
    {
        "ftp.uniprot.org",
        "rest.uniprot.org",
        "ftp.ebi.ac.uk",
        "current.geneontology.org",
        "release.geneontology.org",
        "purl.obolibrary.org",
        "zenodo.org",
    }
)


#: Identity of UniProt's published per-protein ProtT5 vectors (encoder + pooling, not the
#: data release). Embedding reuse across releases is valid only while this is identical.
PUBLISHED_FINGERPRINT = "uniprot-published-prott5-xl-u50|mean-residue|l2"


# --------------------------------------------------------------------------- parsing


@dataclass(frozen=True)
class FastaRecord:
    accession: str
    entry_name: str | None
    reviewed: bool
    protein_name: str | None
    organism: str | None
    taxon_id: int | None
    gene: str | None
    sequence: str


def _open_text(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


_UNIPROT_HEADER = re.compile(
    r"^>?(?P<db>sp|tr)\|(?P<acc>[^|\s]+)\|(?P<entry>\S+)(?:\s+(?P<name>.*?))?"
    r"(?:\s+OS=(?P<os>.*?))?(?:\s+OX=(?P<ox>\d+))?(?:\s+GN=(?P<gn>\S+))?"
    r"(?:\s+PE=(?P<pe>\d))?(?:\s+SV=(?P<sv>\d+))?\s*$"
)


def parse_uniprot_header(header: str) -> FastaRecord:
    """Parse ``>sp|ACC|ENTRY Name OS=... OX=... GN=... PE=.. SV=..`` (sequence empty)."""
    match = _UNIPROT_HEADER.match(header.strip())
    if not match:
        raise ValueError(f"Not a UniProtKB FASTA header: {header[:60]!r}")
    ox = match["ox"]
    return FastaRecord(
        accession=match["acc"],
        entry_name=match["entry"],
        reviewed=match["db"] == "sp",
        protein_name=match["name"] or None,
        organism=match["os"] or None,
        taxon_id=int(ox) if ox else None,
        gene=match["gn"] or None,
        sequence="",
    )


def iter_fasta(path: Path) -> Iterator[FastaRecord]:
    def build(header: str, chunks: list[str]) -> FastaRecord:
        record = parse_uniprot_header(header)
        return replace(record, sequence=normalize_sequence("".join(chunks)))

    header: str | None = None
    chunks: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    yield build(header, chunks)
                header, chunks = line, []
            elif line:
                chunks.append(line)
    if header is not None:
        yield build(header, chunks)


@dataclass(frozen=True)
class GafRecord:
    accession: str
    symbol: str
    relation: str
    negated: bool
    go_id: str
    reference: str
    evidence_code: str
    with_from: str
    aspect: str
    taxon: str
    date: str
    assigned_by: str
    extension: str
    gene_product_form: str


def iter_gaf(path: Path, accessions: set[str] | None = None) -> Iterator[GafRecord]:
    """Stream UniProtKB rows of a GAF 2.x file, optionally restricted to ``accessions``."""
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith("!"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 15 or cols[0] != "UniProtKB":
                continue
            if accessions is not None and cols[1] not in accessions:
                continue
            qualifiers = cols[3].split("|") if cols[3] else []
            negated = "NOT" in qualifiers
            relation = next((q for q in qualifiers if q != "NOT"), "")
            yield GafRecord(
                accession=cols[1],
                symbol=cols[2],
                relation=relation,
                negated=negated,
                go_id=cols[4],
                reference=cols[5],
                evidence_code=cols[6],
                with_from=cols[7],
                aspect=cols[8],
                taxon=cols[12],
                date=cols[13],
                assigned_by=cols[14],
                extension=cols[15] if len(cols) > 15 else "",
                gene_product_form=cols[16] if len(cols) > 16 else "",
            )


class H5Embeddings:
    """Published per-protein embeddings: one dataset per accession (UniProt layout)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def rows(self, accessions: Iterable[str]) -> Iterator[tuple[str, np.ndarray]]:
        with h5py.File(self.path, "r") as handle:
            for accession in accessions:
                if accession in handle:
                    yield accession, np.asarray(handle[accession][()], dtype=np.float32)

    def load(self, accessions: Iterable[str]) -> dict[str, np.ndarray]:
        return dict(self.rows(accessions))


EmbeddingSource = Callable[
    [list[FastaRecord]], Mapping[str, np.ndarray] | Iterable[tuple[str, np.ndarray]]
]


# --------------------------------------------------------------------------- download


def download(url: str, dest: Path, expected_sha256: str | None = None, retries: int = 3) -> str:
    """Stream an allowlisted official file to ``dest`` with resume and integrity check.

    Returns the SHA-256 of the complete file. Retries are bounded and logged.
    """
    host = urlparse(url).hostname
    if urlparse(url).scheme != "https" or host not in ALLOWED_HOSTS:
        raise ValueError(f"Refusing to download from non-allowlisted URL: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    resume = True
    for attempt in range(1, retries + 1):
        offset = partial.stat().st_size if resume and partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with httpx.stream(
                "GET", url, headers=headers, timeout=60, follow_redirects=True
            ) as response:
                if response.status_code == 416 and offset:
                    if expected_sha256 and sha256_file(partial) == expected_sha256:
                        break
                    # The partial file may belong to an older, larger release.
                    resume = False
                    if attempt < retries:
                        continue
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with partial.open(mode) as handle:
                    for block in response.iter_bytes(1 << 20):
                        handle.write(block)
            break
        except httpx.HTTPError as exc:
            log.warning("download %s failed (attempt %d/%d): %s", url, attempt, retries, exc)
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    digest = sha256_file(partial)
    if expected_sha256 and digest != expected_sha256:
        raise SnapshotError(f"Checksum mismatch for {url}")
    partial.replace(dest)
    return digest


GO_RELEASES = "https://release.geneontology.org"
GO_CURRENT = "https://current.geneontology.org"
SWISSPROT_FASTA = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/uniprot_sprot.fasta.gz"
)
GOA_UNIPROT = "https://ftp.ebi.ac.uk/pub/databases/GO/goa/UNIPROT/goa_uniprot_all.gaf.gz"
MODEL_ORGANISM_GAFS = (
    "ARATH",
    "CAEEL",
    "CHICK",
    "DANRE",
    "DROME",
    "ECOLI",
    "HUMAN",
    "MOUSE",
    "RAT",
    "SCHPO",
    "YEAST",
)

SUBSETS: dict[str, dict[str, str]] = {
    # Small real-data subsets: organism-restricted reviewed proteins and species GAF.
    "yeast": {
        "fasta": "https://rest.uniprot.org/uniprotkb/stream?format=fasta&compressed=true"
        "&query=%28reviewed%3Atrue%29+AND+%28organism_id%3A559292%29",
        # GOA proteome file: UniProtKB identifiers (the SGD GAF uses SGD IDs instead).
        "gaf": "https://ftp.ebi.ac.uk/pub/databases/GO/goa/YEAST/goa_yeast.gaf.gz",
    },
    "human": {
        "fasta": "https://rest.uniprot.org/uniprotkb/stream?format=fasta&compressed=true"
        "&query=%28reviewed%3Atrue%29+AND+%28organism_id%3A9606%29",
        "gaf": f"{GO_CURRENT}/annotations/gaf/HUMAN-uniprot.gaf.gz",
    },
    "full": {
        "fasta": SWISSPROT_FASTA,
        "gaf": GOA_UNIPROT,
    },
    "swissprot": {
        "fasta": SWISSPROT_FASTA,
        "gaf": GOA_UNIPROT,
        **{
            f"gaf_{code.lower()}": f"{GO_CURRENT}/annotations/gaf/{code}-uniprot.gaf.gz"
            for code in MODEL_ORGANISM_GAFS
        },
    },
}
COMMON_SOURCES = {
    "obo": f"{GO_CURRENT}/ontology/go-basic.obo",
    "embeddings": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/embeddings/uniprot_sprot/per-protein.h5",
    "reldate": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/"
    "knowledgebase/complete/reldate.txt",
}
SOURCE_FILES = {
    "fasta": "proteins.fasta.gz",
    "gaf": "annotations.gaf.gz",
    "obo": "go-basic.obo",
    "embeddings": "per-protein.h5",
    "reldate": "reldate.txt",
    **{f"gaf_{code.lower()}": f"{code}-uniprot.gaf.gz" for code in MODEL_ORGANISM_GAFS},
}


def download_sources(dest: Path, subset: str, *, go_release: str | None = None) -> Path:
    """Download official files for ``subset`` and write ``sources.json`` provenance.

    A file already downloaded from the same URL (and still matching its recorded digest)
    is reused; files whose source URL changed are fetched again.
    """
    urls = {**SUBSETS[subset], **COMMON_SOURCES}
    if go_release:
        if datetime.fromisoformat(go_release).date().isoformat() != go_release:
            raise ValueError("GO release must be a date in YYYY-MM-DD format")
        urls = {
            name: url.replace(GO_CURRENT, f"{GO_RELEASES}/{go_release}", 1)
            if url.startswith(f"{GO_CURRENT}/")
            else url
            for name, url in urls.items()
        }
    previous: dict[str, dict] = {}
    if (dest / "sources.json").exists():
        recorded = json.loads((dest / "sources.json").read_text(encoding="utf-8"))
        previous = {f["name"]: f for f in recorded.get("files", [])}
    records = []
    for key, url in urls.items():
        target = dest / SOURCE_FILES[key]
        old = previous.get(key)
        if (
            old
            and old.get("url") == url
            and target.exists()
            and sha256_file(target) == old.get("sha256")
        ):
            records.append(old)
            continue
        digest = download(url, target)
        records.append(
            {
                "name": key,
                "url": url,
                "sha256": digest,
                "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
    (dest / "sources.json").write_text(
        json.dumps({"subset": subset, "files": records}, indent=2), encoding="utf-8"
    )
    return dest


def uniprot_release(reldate: Path) -> str | None:
    for line in reldate.read_text(encoding="utf-8").splitlines():
        if "Release" in line:
            return line.split("Release", 1)[1].split()[0]
    return None


# --------------------------------------------------------------------------- building


@dataclass
class SourceFiles:
    fasta: Path
    gaf: list[Path]
    obo: Path
    records: list[SourceRecord] = field(default_factory=list)
    uniprot_release: str = "unknown"

    @classmethod
    def from_download(cls, directory: Path) -> SourceFiles:
        provenance = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
        release = uniprot_release(directory / SOURCE_FILES["reldate"]) or "unknown"
        records = [
            SourceRecord(
                name=entry["name"],
                url=entry["url"],
                sha256=entry["sha256"],
                retrieved_at=entry["retrieved_at"],
                release=release if entry["name"] in {"fasta", "embeddings", "reldate"} else None,
            )
            for entry in provenance["files"]
        ]
        return cls(
            fasta=directory / SOURCE_FILES["fasta"],
            gaf=[
                directory / SOURCE_FILES[r.name]
                for r in records
                if r.name == "gaf" or r.name.startswith("gaf_")
            ],
            obo=directory / SOURCE_FILES["obo"],
            records=records,
            uniprot_release=release,
        )


@dataclass
class BuildReport:
    proteins: int = 0
    proteins_with_vectors: int = 0
    invalid_vectors: int = 0
    annotations: int = 0
    unmapped_go_ids: int = 0
    aspect_mismatches: int = 0
    skipped_sequences: int = 0
    notes: list[str] = field(default_factory=list)


def build_snapshot(
    root: Path,
    snapshot_id: str,
    kind: SnapshotKind,
    sources: SourceFiles,
    embeddings: EmbeddingSource,
    encoder: EncoderRecord,
    method: MethodConfig,
    *,
    cutoff: str | None = None,
    code_commit: str | None = None,
) -> tuple[Path, BuildReport]:
    """Parse, join, compute derived artifacts, validate and move into place.

    The snapshot becomes visible only after every artifact is written and validated; a
    failure leaves no partial snapshot and never touches the active pointer.
    """
    final = snapshot_path(root, snapshot_id)
    if final.exists():
        raise SnapshotError(f"Snapshot {snapshot_id} already exists; snapshots are immutable")
    staging = snapshots_dir(root) / f".staging-{snapshot_id}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    report = BuildReport()
    try:
        _build_into(
            staging,
            snapshot_id,
            kind,
            sources,
            embeddings,
            encoder,
            method,
            cutoff,
            code_commit,
            report,
        )
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final, report


def _build_into(
    out: Path,
    snapshot_id: str,
    kind: SnapshotKind,
    sources: SourceFiles,
    embeddings: EmbeddingSource,
    encoder: EncoderRecord,
    method: MethodConfig,
    cutoff: str | None,
    code_commit: str | None,
    report: BuildReport,
) -> None:
    policy = method.evidence.positive_policy
    shutil.copyfile(sources.obo, out / "go-basic.obo")
    ontology = Ontology.from_obo(out / "go-basic.obo")

    proteins: list[FastaRecord] = []
    seen: set[str] = set()
    for record in iter_fasta(sources.fasta):
        if not record.reviewed or record.accession in seen:
            report.skipped_sequences += 1
            continue
        seen.add(record.accession)
        proteins.append(record)
    proteins.sort(key=lambda r: r.accession)
    report.proteins = len(proteins)
    if not proteins:
        raise SnapshotError("No reviewed proteins parsed from the FASTA source")
    pid = {r.accession: i for i, r in enumerate(proteins)}

    raw_vectors = embeddings(proteins)
    ordered_vectors: Iterator[tuple[str, np.ndarray]]
    if isinstance(raw_vectors, Mapping):
        ordered_vectors = (
            (r.accession, raw_vectors[r.accession]) for r in proteins if r.accession in raw_vectors
        )
    else:
        ordered_vectors = iter(raw_vectors)
    vector_rows: dict[str, int] = {}
    work_matrix = out / ".normalized-vectors"
    shape = (len(proteins), EMBEDDING_DIM)
    matrix = (
        np.memmap(work_matrix, mode="w+", dtype=np.float32, shape=shape)
        if len(proteins) > 65536
        else np.empty(shape, dtype=np.float32)
    )
    for accession, raw in ordered_vectors:
        if accession not in pid or accession in vector_rows:
            continue
        try:
            matrix[len(vector_rows)] = normalize_vectors(raw, EMBEDDING_DIM)[0]
        except InvalidVectorError:
            report.invalid_vectors += 1
            continue
        vector_rows[accession] = len(vector_rows)
    del ordered_vectors, raw_vectors
    report.proteins_with_vectors = len(vector_rows)
    if len(vector_rows) < 2:
        raise SnapshotError("Fewer than two proteins have valid embeddings")
    matrix = matrix[: len(vector_rows)]
    row_pid = np.asarray([pid[a] for a in vector_rows], dtype=np.int64)

    annotations = []
    seen_annotations = set()
    accessions = set(pid)
    annotation_source_counts = {}
    for gaf_path in sources.gaf:
        mapped = 0
        for rec in iter_gaf(gaf_path, accessions):
            try:
                go_id = ontology.canonical(rec.go_id)
            except OntologyError:
                report.unmapped_go_ids += 1
                continue
            aspect = ontology.aspect(go_id)
            if rec.aspect and Aspect.from_gaf(rec.aspect) != aspect:
                report.aspect_mismatches += 1
                continue
            if cutoff and (
                not rec.date
                or len(rec.date) != 8
                or not rec.date.isdigit()
                or rec.date > cutoff.replace("-", "")
            ):
                continue  # research snapshots never contain post-cutoff annotations
            mapped += 1
            key = (
                rec.accession,
                go_id,
                rec.evidence_code,
                rec.relation,
                rec.negated,
                rec.reference,
                rec.assigned_by,
                rec.date,
                rec.with_from,
                rec.extension,
                rec.gene_product_form,
            )
            if key not in seen_annotations:
                seen_annotations.add(key)
                annotations.append((rec, go_id, aspect))
        annotation_source_counts[f"annotations_from:{gaf_path.name}"] = mapped
        if mapped == 0 and gaf_path.name.endswith("-uniprot.gaf.gz") and cutoff is None:
            raise SnapshotError(f"No reviewed accessions matched annotation source {gaf_path.name}")
    del seen_annotations
    report.annotations = len(annotations)
    if not annotations:
        raise SnapshotError(
            "No GAF annotations matched the reference proteins (expected UniProtKB "
            "identifiers in GAF columns 1-2)"
        )

    # Label matrices over vector rows.
    direct_sets: dict[int, set[str]] = {}
    negated_sets: dict[int, set[str]] = {}
    for rec, go_id, _ in annotations:
        row = vector_rows.get(rec.accession)
        if row is None:
            continue
        if rec.negated:
            negated_sets.setdefault(row, set()).add(go_id)
        elif is_policy_positive(rec.evidence_code, rec.relation, rec.negated, policy):
            direct_sets.setdefault(row, set()).add(go_id)
    propagated_sets = {r: ontology.closure(t) for r, t in direct_sets.items()}
    term_ids = sorted(
        {t for terms in propagated_sets.values() for t in terms}
        | {t for terms in negated_sets.values() for t in terms}
    )
    term_col = {t: i for i, t in enumerate(term_ids)}
    n_rows = len(vector_rows)

    def to_csr(sets: dict[int, set[str]]) -> sp.csr_matrix:
        rows, cols = [], []
        for r, terms in sets.items():
            for t in terms:
                rows.append(r)
                cols.append(term_col[t])
        data = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)), shape=(n_rows, len(term_ids)))

    labels = LabelMatrices(
        propagated=to_csr(propagated_sets), direct=to_csr(direct_sets), negated=to_csr(negated_sets)
    )
    save_labels(out / "labels.npz", labels)
    np.save(out / "term_ids.npy", np.asarray(term_ids, dtype="U10"))

    prototypes = build_prototypes(
        labels.propagated, matrix, method.candidates.min_prototype_support
    )
    np.save(out / "functions.npy", prototypes.sums)
    np.save(out / "function_ids.npy", prototypes.term_index)
    np.save(out / "function_support.npy", prototypes.support)

    pca_mean, pca_components = fit_pca(matrix, method.features.pca_components)
    np.savez(out / "pca.npz", mean=pca_mean, components=pca_components)
    sequences = [proteins[pid[a]].sequence for a in vector_rows]
    np.save(
        out / "protein_features.npy",
        protein_descriptors(sequences, matrix, pca_mean, pca_components),
    )

    index = build_index(matrix)
    faiss.write_index(index, str(out / "proteins.faiss"))
    np.save(out / "protein_ids.npy", row_pid)

    # Term statistics: counts are over proteins with any positive in the term's aspect.
    term_aspect = [ontology.aspect(t) for t in term_ids]
    counts = np.asarray(labels.propagated.sum(axis=0)).ravel()
    annotated = {
        a: max(
            1,
            int(
                (
                    labels.direct[:, [i for i, x in enumerate(term_aspect) if x == a]].getnnz(
                        axis=1
                    )
                    > 0
                ).sum()
            ),
        )
        for a in Aspect
    }
    stats_rows = []
    for i, t in enumerate(term_ids):
        a = term_aspect[i]
        freq = counts[i] / annotated[a]
        ic = float(-np.log2((counts[i] + 1) / (annotated[a] + 1)))
        stats_rows.append(
            (t, a.value, i, int(counts[i]), int(counts[i]), float(freq), ic, ontology.depth.get(t))
        )

    calibration = _calibrate(
        labels,
        term_aspect,
        ontology,
        term_ids,
        index,
        matrix,
        [proteins[pid[a]].sequence for a in vector_rows],
        stats_rows,
    )

    del matrix, index
    work_matrix.unlink(missing_ok=True)

    _write_duckdb(
        out / "biology.duckdb",
        proteins,
        vector_rows,
        annotations,
        ontology,
        stats_rows,
        sources,
        policy,
    )

    from protloom.data.taxonomy import prepare_taxonomy

    taxonomy, taxon_sources, taxon_status = prepare_taxonomy(
        sources.obo.parent, ontology, {p.taxon_id for p in proteins if p.taxon_id}, cutoff
    )
    if taxonomy.available:
        (out / "taxonomy.json").write_text(taxonomy.model_dump_json(), encoding="utf-8")
    manifest = Manifest(
        snapshot_id=snapshot_id,
        kind=kind,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        cutoff=cutoff,
        sources=[
            *sources.records,
            *taxon_sources,
            SourceRecord(
                name="go-basic.obo",
                release=ontology.data_version or None,
                sha256=sha256_file(out / "go-basic.obo"),
            ),
        ],
        encoder=encoder,
        evidence_policy=policy,
        propagation_relations=["is_a", "part_of"],
        counts={
            "proteins": report.proteins,
            "proteins_with_vectors": report.proteins_with_vectors,
            "annotations": report.annotations,
            "terms_with_labels": len(term_ids),
            "prototypes": len(prototypes.term_index),
            "invalid_vectors": report.invalid_vectors,
            "unmapped_go_ids": report.unmapped_go_ids,
            "aspect_mismatches": report.aspect_mismatches,
            **annotation_source_counts,
        },
        coverage={"embedding": report.proteins_with_vectors / max(report.proteins, 1)},
        calibration=calibration,
        feature_version=FEATURE_VERSION,
        min_prototype_support=method.candidates.min_prototype_support,
        pca_components=int(pca_components.shape[0]),
        code_commit=code_commit,
        build_parameters={
            "method_fingerprint": method.fingerprint(),
            "uniprot_release": sources.uniprot_release,
            "taxonomy": taxon_status,
        },
    )
    manifest.artifacts = {name: sha256_file(out / name) for name in ARTIFACTS}
    if taxonomy.available:
        manifest.artifacts["taxonomy.json"] = sha256_file(out / "taxonomy.json")
        manifest.counts["constraint_terms"] = len(taxonomy.rules)
        manifest.counts["mapped_taxa"] = len(taxonomy.lineages)
    manifest.validation = validate_snapshot_dir(out, manifest)
    (out / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    if manifest.validation["status"] != "passed":
        raise SnapshotError(f"Snapshot validation failed: {manifest.validation}")


def _calibrate(
    labels: LabelMatrices,
    term_aspect: list[Aspect],
    ontology: Ontology,
    term_ids: list[str],
    index: faiss.Index,
    matrix: np.ndarray,
    sequences: list[str],
    stats_rows: list[tuple],
) -> Calibration:
    """Estimate n_ref (90th percentile of non-redundant direct terms per annotated protein)
    and similarity bounds (10th/90th percentile of top-1 eligible neighbor cosine)."""
    n_ref: dict[Aspect, float] = {}
    direct = labels.direct
    for aspect in Aspect:
        cols = {i for i, a in enumerate(term_aspect) if a == aspect}
        per_protein = []
        for r in range(direct.shape[0]):
            terms = [
                term_ids[c]
                for c in direct.indices[direct.indptr[r] : direct.indptr[r + 1]]
                if c in cols
            ]
            if terms:
                per_protein.append(len(ontology.leaves(terms)))
        n_ref[aspect] = float(max(1.0, np.percentile(per_protein, 90))) if per_protein else 1.0
    rng = np.random.default_rng(0)
    sample = rng.choice(matrix.shape[0], size=min(2000, matrix.shape[0]), replace=False)
    hashes = [hashlib.sha256(s.encode()).hexdigest() for s in sequences]
    sims, rows = index.search(matrix[sample], min(8, matrix.shape[0]))
    top = []
    for i, q in enumerate(sample):
        for s, r in zip(sims[i], rows[i], strict=True):
            if r != q and r >= 0 and hashes[r] != hashes[q]:
                top.append(float(s))
                break
    low, high = np.percentile(top, [10, 90]) if top else (0.0, 1.0)
    if high - low < 1e-3:
        low, high = low - 0.05, high + 0.05
    ic_max = {a: max([r[6] for r in stats_rows if r[1] == a.value] or [1.0]) for a in Aspect}
    return Calibration(
        n_ref=n_ref,
        similarity_low=float(low),
        similarity_high=float(high),
        information_content_max=ic_max,
    )


def _write_duckdb(
    path: Path,
    proteins: list[FastaRecord],
    vector_rows: dict[str, int],
    annotations: list,
    ontology: Ontology,
    stats_rows: list[tuple],
    sources: SourceFiles,
    policy: str,
) -> None:
    # COPY avoids one SQL execution per annotation. The temporary file lives inside the
    # staging directory, so an interrupted build leaves the published snapshot untouched.
    batch = path.with_suffix(".load.csv")
    con = duckdb.connect(str(path))

    def load(table: str, records: Iterable[tuple]) -> None:
        null_marker = "__PROTLOOM_SQL_NULL__"
        with batch.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            for record in records:
                writer.writerow(null_marker if value is None else value for value in record)
        if batch.stat().st_size:
            con.execute(
                f"COPY {table} FROM ? (FORMAT CSV, AUTO_DETECT FALSE, HEADER FALSE, "
                "NULL '__PROTLOOM_SQL_NULL__')",
                [str(batch.resolve())],
            )

    try:
        con.execute("BEGIN TRANSACTION")
        con.execute(SCHEMA_SQL)
        load(
            "proteins",
            (
                (
                    i,
                    r.accession,
                    r.entry_name,
                    r.protein_name,
                    r.gene,
                    r.taxon_id,
                    r.organism,
                    r.sequence,
                    len(r.sequence),
                    sequence_sha256(r.sequence),
                    r.reviewed,
                    sources.uniprot_release,
                    vector_rows.get(r.accession),
                )
                for i, r in enumerate(proteins)
            ),
        )
        aliases = []
        for i, r in enumerate(proteins):
            if r.entry_name:
                aliases.append((r.entry_name.upper(), i, "entry_name"))
            if r.gene:
                aliases.append((r.gene.upper(), i, "gene_name"))
        load("accession_aliases", aliases)
        pid = {r.accession: i for i, r in enumerate(proteins)}
        load(
            "annotations",
            (
                (
                    n,
                    pid[rec.accession],
                    go_id,
                    rec.go_id,
                    aspect.value,
                    rec.evidence_code,
                    (g.value if (g := evidence_group(rec.evidence_code)) else None),
                    rec.relation or None,
                    rec.negated,
                    rec.reference or None,
                    rec.with_from or None,
                    rec.assigned_by or None,
                    rec.date or None,
                    rec.taxon or None,
                    rec.extension or None,
                    rec.gene_product_form or None,
                    "GOA",
                    is_policy_positive(rec.evidence_code, rec.relation, rec.negated, policy),
                )
                for n, (rec, go_id, aspect) in enumerate(annotations)
            ),
        )
        load(
            "go_terms",
            (
                (
                    t.id,
                    t.name,
                    t.namespace,
                    t.definition,
                    t.obsolete,
                    t.replaced_by[0] if len(t.replaced_by) == 1 else None,
                )
                for t in ontology.terms.values()
            ),
        )
        load("go_relationships", ontology.edges)
        load("function_statistics", stats_rows)
        load(
            "dataset_versions",
            ((s.name, s.release, s.url, s.retrieved_at, s.sha256, None) for s in sources.records),
        )
        con.execute(INDEX_SQL)
        con.commit()
        con.execute("CHECKPOINT")
    finally:
        con.close()
        batch.unlink(missing_ok=True)


def _scalar(con: duckdb.DuckDBPyConnection, sql: str) -> int:
    row = con.execute(sql).fetchone()
    return int(row[0]) if row else 0


def validate_snapshot_dir(path: Path, manifest: Manifest) -> dict[str, str]:
    """Referential integrity, shapes, vector norms and a self-retrieval sample query."""
    checks: dict[str, str] = {}
    try:
        vectors = VectorIndex.load(path / "proteins.faiss", path / "protein_ids.npy")
        con = duckdb.connect(str(path / "biology.duckdb"), read_only=True)
        try:
            mapped = con.execute(
                "SELECT protein_id, vector_row FROM proteins WHERE vector_row IS NOT NULL "
                "ORDER BY vector_row"
            ).fetchall()
            orphan = _scalar(
                con,
                "SELECT count(*) FROM annotations a LEFT JOIN proteins p USING (protein_id) "
                "WHERE p.protein_id IS NULL",
            )
            unknown_terms = _scalar(
                con,
                "SELECT count(*) FROM annotations a LEFT JOIN go_terms t USING (go_id) "
                "WHERE t.go_id IS NULL",
            )
        finally:
            con.close()
        if [r for _, r in mapped] != list(range(len(vectors))):
            raise SnapshotError("vector_row values are not a dense 0..N-1 range")
        if not np.array_equal(np.asarray([p for p, _ in mapped]), vectors.protein_ids):
            raise SnapshotError("protein_ids.npy does not match DuckDB vector_row mapping")
        if orphan or unknown_terms:
            raise SnapshotError(f"{orphan} orphan annotations, {unknown_terms} unknown terms")
        sample_rows = np.arange(min(16, len(vectors)))
        sample = vectors.vectors(sample_rows)
        norms = np.linalg.norm(sample, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            raise SnapshotError("Stored vectors are not L2-normalized")
        hits = vectors.search(sample, 1)
        if not np.allclose(hits.similarities[:, 0], 1.0, atol=1e-4):
            raise SnapshotError("Self-retrieval sample query failed")
        with np.load(path / "labels.npz") as data:
            if tuple(data["shape"]) != (len(vectors), len(np.load(path / "term_ids.npy"))):
                raise SnapshotError("Label matrix shape mismatch")
        features = np.load(path / "protein_features.npy")
        if features.shape[0] != len(vectors) or not np.isfinite(features).all():
            raise SnapshotError("Protein feature artifact invalid")
        checks["status"] = "passed"
        checks["checked_at"] = datetime.now(UTC).isoformat(timespec="seconds")
        checks["vectors"] = str(len(vectors))
    except (SnapshotError, OSError, ValueError, duckdb.Error) as exc:
        checks["status"] = "failed"
        checks["error"] = str(exc)
    return checks


# --------------------------------------------------------------------------- CLI


def _snapshot_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="protloom.data.preparation",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="Download official source files (network required)")
    dl.add_argument("--dest", type=Path, required=True)
    dl.add_argument("--subset", choices=sorted(SUBSETS), default="yeast")
    dl.add_argument(
        "--go-release", help="Pin GO Consortium files to an archived YYYY-MM-DD release"
    )
    files = sub.add_parser("files", help="Build a snapshot from downloaded source files")
    files.add_argument("--root", type=Path, required=True)
    files.add_argument("--sources", type=Path, required=True)
    files.add_argument(
        "--kind", choices=["production", "research", "real_subset"], default="real_subset"
    )
    files.add_argument("--snapshot-id")
    files.add_argument("--cutoff", help="YYYY-MM-DD; annotations after this date are excluded")
    files.add_argument("--code-commit", help="Source revision used for the build")
    files.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.command == "download":
        download_sources(args.dest, args.subset, go_release=args.go_release)
        return
    method = MethodConfig()
    sources = SourceFiles.from_download(args.sources)
    h5 = H5Embeddings(args.sources / SOURCE_FILES["embeddings"])
    encoder = EncoderRecord(
        name="UniProt per-protein ProtT5-XL-U50 embeddings",
        revision=sources.uniprot_release,
        fingerprint=PUBLISHED_FINGERPRINT,
        compatibility="unverified: run protloom.providers.prott5 compat check",
    )
    path, report = build_snapshot(
        args.root,
        args.snapshot_id or _snapshot_id(args.kind),
        args.kind,
        sources,
        lambda recs: h5.rows(r.accession for r in recs),
        encoder,
        method,
        cutoff=args.cutoff,
        code_commit=args.code_commit,
    )
    log.info("build report: %s", report)
    log.info("snapshot written to %s", path)
    if args.publish:
        publish(args.root, path.name)
        log.info("published %s", path.name)


if __name__ == "__main__":
    main()
