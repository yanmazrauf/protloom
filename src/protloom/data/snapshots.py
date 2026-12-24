"""Immutable reference snapshots, the active-version pointer, rollback and retention.

Layout under a reference root::

    snapshots/<id>/manifest.json, biology.duckdb, proteins.faiss, protein_ids.npy, ...
    active_version.json   (product roots only; research never follows it)

A snapshot directory is written as ``snapshots/.staging-<id>`` and renamed into place
only after validation; the pointer is replaced atomically afterwards. On Modal the caller
must additionally ``commit()`` the Volume (see ``deployment/modal_app.py``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

from protloom.data.prototypes import Prototypes
from protloom.data.reference import ReferenceStore
from protloom.data.taxonomy import TaxonConstraints
from protloom.data.vectors import VectorIndex
from protloom.ontology import Aspect, Ontology

MANIFEST_SCHEMA = "1"
SNAPSHOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
POINTER = "active_version.json"

ARTIFACTS = (
    "biology.duckdb",
    "proteins.faiss",
    "protein_ids.npy",
    "term_ids.npy",
    "labels.npz",
    "functions.npy",
    "function_ids.npy",
    "function_support.npy",
    "protein_features.npy",
    "pca.npz",
    "go-basic.obo",
)


SnapshotKind = Literal["production", "research", "synthetic_fixture", "real_subset"]


class SnapshotError(RuntimeError):
    pass


class SourceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    release: str | None = None
    url: str | None = None
    sha256: str | None = None
    retrieved_at: str | None = None


class EncoderRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    revision: str | None = None
    pooling: str = "mean over residue tokens"
    preprocessing: str = "uppercase; U/Z/O/B -> X; space-separated residues"
    dim: int = 1024
    dtype: str = "float32"
    normalization: str = "l2"
    fingerprint: str
    compatibility: str | None = Field(
        None, description="Result of the published-vs-runtime embedding agreement check"
    )


class Calibration(BaseModel):
    """Reference-derived constants for the knowledge (k) and similarity (s) scalars."""

    model_config = ConfigDict(extra="forbid")
    n_ref: dict[Aspect, float]
    similarity_low: float
    similarity_high: float
    information_content_max: dict[Aspect, float]


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = MANIFEST_SCHEMA
    snapshot_id: str
    kind: SnapshotKind
    created_at: str
    cutoff: str | None = None
    sources: list[SourceRecord]
    encoder: EncoderRecord
    evidence_policy: str
    propagation_relations: list[str]
    index: str = "faiss.IndexFlatIP (exact cosine on L2-normalized float32)"
    counts: dict[str, int]
    coverage: dict[str, float]
    calibration: Calibration
    feature_version: str
    min_prototype_support: int
    pca_components: int
    artifacts: dict[str, str] = Field(default_factory=dict, description="file -> sha256")
    code_commit: str | None = None
    validation: dict[str, str] = Field(default_factory=dict)
    build_parameters: dict[str, str] = Field(default_factory=dict)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def snapshots_dir(root: Path) -> Path:
    return root / "snapshots"


def snapshot_path(root: Path, snapshot_id: str) -> Path:
    if not SNAPSHOT_ID.match(snapshot_id):
        raise SnapshotError(f"Invalid snapshot id: {snapshot_id!r}")
    return snapshots_dir(root) / snapshot_id


def read_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json((path / "manifest.json").read_text(encoding="utf-8"))


def verify_checksums(path: Path, manifest: Manifest) -> None:
    missing = [name for name in ARTIFACTS if not (path / name).is_file()]
    if missing:
        raise SnapshotError(f"Snapshot {manifest.snapshot_id} is missing {missing}")
    if not set(ARTIFACTS).issubset(manifest.artifacts):
        raise SnapshotError("Snapshot manifest is missing required checksums")
    for name, expected in manifest.artifacts.items():
        if sha256_file(path / name) != expected:
            raise SnapshotError(f"Checksum mismatch for {name} in {manifest.snapshot_id}")


def list_snapshots(root: Path) -> list[str]:
    base = snapshots_dir(root)
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))


def active_snapshot_id(root: Path) -> str | None:
    pointer = root / POINTER
    if not pointer.is_file():
        return None
    return json.loads(pointer.read_text(encoding="utf-8")).get("active")


def _write_pointer(root: Path, payload: dict[str, object]) -> None:
    tmp = root / f".{POINTER}.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(root / POINTER)


def publish(root: Path, snapshot_id: str, *, verify: bool = True) -> None:
    """Point ``active_version.json`` at a complete, validated snapshot.

    The previous active snapshot is recorded for :func:`rollback`.
    """
    path = snapshot_path(root, snapshot_id)
    manifest = read_manifest(path)
    if manifest.snapshot_id != snapshot_id:
        raise SnapshotError("Manifest ID does not match directory name")
    if manifest.kind == "research":
        raise SnapshotError("Research snapshots are never published to the product pointer")
    if manifest.validation.get("status") != "passed":
        raise SnapshotError(f"Snapshot {snapshot_id} has not passed validation")
    if verify:
        verify_checksums(path, manifest)
    previous = active_snapshot_id(root)
    if previous == snapshot_id:
        return
    _write_pointer(
        root,
        {
            "active": snapshot_id,
            "previous": previous if previous != snapshot_id else None,
            "published_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )


def rollback(root: Path) -> str:
    """Re-activate the previously active snapshot; returns its ID."""
    pointer = root / POINTER
    if not pointer.is_file():
        raise SnapshotError("No active snapshot to roll back from")
    state = json.loads(pointer.read_text(encoding="utf-8"))
    previous = state.get("previous")
    if not previous or not snapshot_path(root, previous).is_dir():
        raise SnapshotError("No previous snapshot available for rollback")
    publish(root, previous)
    return previous


def prune(root: Path, keep: int) -> list[str]:
    """Delete old product snapshots beyond the newest ``keep``, never the active/previous.

    Only called explicitly by an operator; research roots are refused.
    """
    if keep < 2:
        raise SnapshotError("Retention must keep at least two snapshots (active + rollback)")
    protected: set[str] = set()
    pointer = root / POINTER
    if pointer.is_file():
        state = json.loads(pointer.read_text(encoding="utf-8"))
        protected = {s for s in (state.get("active"), state.get("previous")) if s}
    candidates = []
    for snapshot_id in list_snapshots(root):
        manifest = read_manifest(snapshot_path(root, snapshot_id))
        if manifest.kind == "research":
            raise SnapshotError("Refusing to prune a root that contains research snapshots")
        candidates.append((manifest.created_at, snapshot_id))
    removable = [s for _, s in sorted(candidates, reverse=True)[keep:] if s not in protected]
    for snapshot_id in removable:
        shutil.rmtree(snapshot_path(root, snapshot_id))
    return removable


@dataclass
class LabelMatrices:
    """Sparse protein × term matrices aligned with vector rows and ``term_ids``."""

    propagated: sp.csr_matrix  # policy positives closed under is_a/part_of
    direct: sp.csr_matrix  # asserted policy positives
    negated: sp.csr_matrix  # asserted NOT annotations (any evidence)

    @cached_property
    def propagated_csc(self) -> sp.csc_matrix:
        return self.propagated.tocsc()


class Snapshot:
    """Read-only artifacts of one snapshot, pinned for the lifetime of a request.

    Light artifacts (manifest, ontology, DuckDB) load eagerly; vectors, label matrices,
    prototypes and features load on first use so a CPU-only endpoint can resolve
    proteins and display annotations without loading the index.
    """

    def __init__(self, path: Path, *, verify: bool = False) -> None:
        self.path = path
        self.manifest = read_manifest(path)
        if verify:
            verify_checksums(path, self.manifest)
        self.id = self.manifest.snapshot_id
        self.ontology = Ontology.from_obo(path / "go-basic.obo")
        self.store = ReferenceStore(path / "biology.duckdb")
        #: Validated optional artifacts mapped onto this snapshot (read-only once loaded).
        self.artifact_cache: dict[tuple, object] = {}

    @cached_property
    def taxonomy(self) -> TaxonConstraints:
        if "taxonomy.json" not in self.manifest.artifacts:
            return TaxonConstraints()
        path = self.path / "taxonomy.json"
        if sha256_file(path) != self.manifest.artifacts["taxonomy.json"]:
            raise SnapshotError("Taxonomy checksum mismatch")
        return TaxonConstraints.model_validate_json(path.read_bytes())

    @cached_property
    def row_taxa(self) -> dict[int, int | None]:
        return self.store.row_taxa()

    @cached_property
    def vectors(self) -> VectorIndex:
        return VectorIndex.load(self.path / "proteins.faiss", self.path / "protein_ids.npy")

    @cached_property
    def term_ids(self) -> np.ndarray:
        return np.load(self.path / "term_ids.npy")

    @cached_property
    def term_col(self) -> dict[str, int]:
        return {str(t): i for i, t in enumerate(self.term_ids)}

    @cached_property
    def labels(self) -> LabelMatrices:
        with np.load(self.path / "labels.npz") as data:
            shape = tuple(data["shape"])
            return LabelMatrices(
                propagated=_csr(data, "propagated", shape),
                direct=_csr(data, "direct", shape),
                negated=_csr(data, "negated", shape),
            )

    @cached_property
    def prototypes(self) -> Prototypes:
        return Prototypes(
            term_index=np.load(self.path / "function_ids.npy"),
            sums=np.load(self.path / "functions.npy"),
            support=np.load(self.path / "function_support.npy"),
        )

    @cached_property
    def protein_features(self) -> np.ndarray:
        return np.load(self.path / "protein_features.npy")

    @cached_property
    def _pca(self) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.path / "pca.npz") as data:
            return data["mean"], data["components"]

    @property
    def pca_mean(self) -> np.ndarray:
        return self._pca[0]

    @property
    def pca_components(self) -> np.ndarray:
        return self._pca[1]

    @cached_property
    def _term_statistics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(self.term_ids)
        aspect = np.empty(n, dtype=object)
        count = np.zeros(n, dtype=np.int64)
        ic = np.zeros(n, dtype=np.float64)
        depth = np.full(n, np.nan)
        for index, term_aspect, positives, info, term_depth in self.store.term_statistics():
            aspect[index] = Aspect(term_aspect)
            count[index] = positives
            ic[index] = info
            depth[index] = np.nan if term_depth is None else term_depth
        return aspect, count, ic, depth

    @property
    def term_aspect(self) -> np.ndarray:
        return self._term_statistics[0]

    @property
    def term_count(self) -> np.ndarray:
        return self._term_statistics[1]

    @property
    def term_ic(self) -> np.ndarray:
        return self._term_statistics[2]

    @cached_property
    def compatible_counts(self) -> np.ndarray:
        """Positive support after taxonomic exclusions, before query-specific removal."""
        matrix = self.labels.propagated_csc
        counts = np.zeros(len(self.term_ids), dtype=np.int64)
        taxa = self.row_taxa
        for col in np.flatnonzero(self.term_count):
            term = str(self.term_ids[col])
            rows = matrix.indices[matrix.indptr[col] : matrix.indptr[col + 1]]
            groups = Counter(taxa[int(row)] for row in rows)
            counts[col] = sum(
                n
                for taxon, n in groups.items()
                if self.taxonomy.decide(self.ontology, term, taxon) != "incompatible"
            )
        return counts

    @cached_property
    def row_sequence_hash(self) -> np.ndarray:
        hashes = np.empty(len(self.vectors), dtype=object)
        for row, digest in self.store.row_sequence_hashes():
            hashes[row] = digest
        return hashes

    @cached_property
    def _rows_by_hash(self) -> dict[str, list[int]]:
        rows: dict[str, list[int]] = {}
        for row, digest in enumerate(self.row_sequence_hash):
            rows.setdefault(digest, []).append(row)
        return rows

    @cached_property
    def aspect_annotated(self) -> dict[Aspect, np.ndarray]:
        """Rows with at least one policy positive per aspect (denominators, PU pools)."""
        out = {}
        for aspect in Aspect:
            cols = np.flatnonzero(self.term_aspect == aspect)
            out[aspect] = np.asarray(self.labels.direct[:, cols].getnnz(axis=1) > 0)
        return out

    def rows_with_sequence(self, digest: str) -> list[int]:
        return self._rows_by_hash.get(digest, [])

    def close(self) -> None:
        self.store.close()


class SnapshotRegistry:
    """Loads snapshots by ID with a small LRU cache; never mixes versions in a request."""

    def __init__(
        self, root: Path, capacity: int = 2, *, active_override: str | None = None
    ) -> None:
        self.root = root
        self.capacity = capacity
        self._active_override = active_override
        self._cache: OrderedDict[str, Snapshot] = OrderedDict()
        self._lock = threading.Lock()

    def active_id(self) -> str | None:
        return self._active_override or active_snapshot_id(self.root)

    def get(self, snapshot_id: str) -> Snapshot:
        with self._lock:
            if snapshot_id in self._cache:
                self._cache.move_to_end(snapshot_id)
                return self._cache[snapshot_id]
            snapshot = Snapshot(snapshot_path(self.root, snapshot_id))
            self._cache[snapshot_id] = snapshot
            while len(self._cache) > self.capacity:
                self._cache.popitem(last=False)  # readers holding it keep their reference
            return snapshot


def _csr(data: np.lib.npyio.NpzFile, prefix: str, shape: tuple[int, ...]) -> sp.csr_matrix:
    return sp.csr_matrix(
        (
            np.ones(len(data[f"{prefix}_indices"]), dtype=np.float32),
            data[f"{prefix}_indices"],
            data[f"{prefix}_indptr"],
        ),
        shape=shape,
    )


def save_labels(path: Path, labels: LabelMatrices) -> None:
    arrays: dict[str, np.ndarray] = {"shape": np.asarray(labels.propagated.shape)}
    for prefix in ("propagated", "direct", "negated"):
        matrix: sp.csr_matrix = getattr(labels, prefix)
        matrix.sort_indices()
        arrays[f"{prefix}_indices"] = matrix.indices.astype(np.int32)
        arrays[f"{prefix}_indptr"] = matrix.indptr.astype(np.int64)
    np.savez_compressed(path, **arrays)  # type: ignore[arg-type]  # numpy stub limitation
