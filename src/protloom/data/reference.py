"""Read-only relational reference store (DuckDB).

``protein_id`` is a stable integer key within a snapshot. ``vector_row`` links a protein
to its row in the FAISS index and label matrices; it is NULL for proteins without a
validated embedding (they remain available for identity lookup and display).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import duckdb

SCHEMA_SQL = """
CREATE TABLE proteins (
    protein_id INTEGER PRIMARY KEY,
    canonical_accession VARCHAR NOT NULL UNIQUE,
    entry_name VARCHAR,
    name VARCHAR,
    gene VARCHAR,
    organism_id INTEGER,
    organism_name VARCHAR,
    sequence VARCHAR NOT NULL,
    length INTEGER NOT NULL,
    sequence_sha256 VARCHAR NOT NULL,
    reviewed BOOLEAN NOT NULL,
    release_id VARCHAR NOT NULL,
    vector_row INTEGER UNIQUE
);
CREATE TABLE accession_aliases (
    alias VARCHAR NOT NULL,
    protein_id INTEGER NOT NULL,
    alias_type VARCHAR NOT NULL
);
CREATE TABLE annotations (
    annotation_id INTEGER PRIMARY KEY,
    protein_id INTEGER NOT NULL,
    go_id VARCHAR NOT NULL,
    source_go_id VARCHAR NOT NULL,
    aspect VARCHAR NOT NULL,
    evidence_code VARCHAR NOT NULL,
    evidence_group VARCHAR,
    relation VARCHAR,
    negated BOOLEAN NOT NULL,
    reference VARCHAR,
    with_from VARCHAR,
    assigned_by VARCHAR,
    annotation_date VARCHAR,
    taxon VARCHAR,
    extension VARCHAR,
    gene_product_form VARCHAR,
    source VARCHAR NOT NULL,
    policy_positive BOOLEAN NOT NULL
);
CREATE TABLE go_terms (
    go_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    namespace VARCHAR NOT NULL,
    definition VARCHAR,
    obsolete BOOLEAN NOT NULL,
    replaced_by VARCHAR
);
CREATE TABLE go_relationships (
    child_go_id VARCHAR NOT NULL,
    parent_go_id VARCHAR NOT NULL,
    relation_type VARCHAR NOT NULL
);
CREATE TABLE function_statistics (
    go_id VARCHAR PRIMARY KEY,
    aspect VARCHAR NOT NULL,
    term_index INTEGER NOT NULL,
    protein_count INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    frequency DOUBLE NOT NULL,
    information_content DOUBLE NOT NULL,
    depth INTEGER
);
CREATE TABLE dataset_versions (
    artifact VARCHAR PRIMARY KEY,
    release_id VARCHAR,
    source_url VARCHAR,
    retrieved_at VARCHAR,
    sha256 VARCHAR,
    details VARCHAR
);
"""

INDEX_SQL = """
CREATE INDEX idx_alias ON accession_aliases(alias);
CREATE INDEX idx_annotation_protein ON annotations(protein_id);
CREATE INDEX idx_annotation_go ON annotations(go_id);
CREATE INDEX idx_relationship_child ON go_relationships(child_go_id);
"""


@dataclass(frozen=True)
class ProteinRecord:
    protein_id: int
    accession: str
    entry_name: str | None
    name: str | None
    gene: str | None
    organism_id: int | None
    organism_name: str | None
    length: int
    sequence_sha256: str
    vector_row: int | None


@dataclass(frozen=True)
class AnnotationRecord:
    protein_id: int
    go_id: str
    aspect: str
    evidence_code: str
    evidence_group: str | None
    relation: str | None
    negated: bool
    reference: str | None
    assigned_by: str | None
    annotation_date: str | None
    policy_positive: bool


_PROTEIN_COLUMNS = (
    "protein_id, canonical_accession, entry_name, name, gene, organism_id, organism_name, "
    "length, sequence_sha256, vector_row"
)
_ANNOTATION_COLUMNS = (
    "protein_id, go_id, aspect, evidence_code, evidence_group, relation, negated, "
    "reference, assigned_by, annotation_date, policy_positive"
)


class ReferenceStore:
    """Read-only, parameterized access to ``biology.duckdb``.

    The shared connection is guarded until results have been fetched.
    """

    def __init__(self, path: Path) -> None:
        self._con = duckdb.connect(str(path), read_only=True)
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> ReferenceStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[tuple]:
        with self._lock:
            return self._con.execute(sql, list(params)).fetchall()

    def protein_by_identifier(self, identifier: str) -> ProteinRecord | None:
        """Exact match on canonical accession, else on a unique alias."""
        identifier = identifier.strip().upper()
        rows = self._fetch_all(
            f"SELECT {_PROTEIN_COLUMNS} FROM proteins WHERE canonical_accession = ?",
            [identifier],
        )
        if not rows:
            rows = self._fetch_all(
                f"SELECT DISTINCT {_PROTEIN_COLUMNS} FROM proteins "
                "WHERE protein_id IN (SELECT protein_id FROM accession_aliases WHERE alias = ?)",
                [identifier],
            )
        return ProteinRecord(*rows[0]) if len(rows) == 1 else None

    def search(self, text: str, organism: str | None, limit: int) -> list[ProteinRecord]:
        """Case-insensitive substring search over names, genes and entry names."""
        pattern = f"%{text.lower()}%"
        sql = (
            f"SELECT {_PROTEIN_COLUMNS} FROM proteins WHERE (lower(name) LIKE ? "
            "OR lower(gene) LIKE ? OR lower(entry_name) LIKE ?)"
        )
        params: list[object] = [pattern, pattern, pattern]
        if organism:
            if organism.isdigit():
                sql += " AND organism_id = ?"
                params.append(int(organism))
            else:
                sql += " AND lower(organism_name) LIKE ?"
                params.append(f"%{organism.lower()}%")
        sql += " ORDER BY canonical_accession LIMIT ?"
        params.append(limit)
        return [ProteinRecord(*row) for row in self._fetch_all(sql, params)]

    def proteins_by_rows(self, vector_rows: Sequence[int]) -> dict[int, ProteinRecord]:
        if not vector_rows:
            return {}
        rows = self._fetch_all(
            f"SELECT {_PROTEIN_COLUMNS} FROM proteins WHERE vector_row IN "
            "(SELECT unnest(?::INTEGER[]))",
            [list(map(int, vector_rows))],
        )
        return {r[-1]: ProteinRecord(*r) for r in rows}

    def sequence(self, protein_id: int) -> str:
        rows = self._fetch_all("SELECT sequence FROM proteins WHERE protein_id = ?", [protein_id])
        if not rows:
            raise KeyError(protein_id)
        return rows[0][0]

    def annotations(self, protein_ids: Iterable[int]) -> list[AnnotationRecord]:
        ids = sorted({int(p) for p in protein_ids})
        if not ids:
            return []
        rows = self._fetch_all(
            f"SELECT {_ANNOTATION_COLUMNS} FROM annotations WHERE protein_id IN "
            "(SELECT unnest(?::INTEGER[])) ORDER BY protein_id, go_id, evidence_code",
            [ids],
        )
        return [AnnotationRecord(*row) for row in rows]

    @cached_property
    def neighbor_evidence(self) -> dict[int, tuple[str, list[tuple[str, str]]]]:
        """Direct positive evidence keyed by vector row for this immutable snapshot."""
        evidence: dict[int, tuple[str, list[tuple[str, str]]]] = {}
        with self._lock:
            result = self._con.execute(
                "SELECT DISTINCT p.vector_row, p.canonical_accession, a.go_id, a.evidence_code "
                "FROM annotations a JOIN proteins p USING (protein_id) "
                "WHERE a.policy_positive AND p.vector_row IS NOT NULL"
            )
            while batch := result.fetchmany(8192):
                for row, accession, term, code in batch:
                    evidence.setdefault(row, (accession, []))[1].append((term, code))
        return evidence

    def term_names(self, go_ids: Iterable[str]) -> dict[str, str]:
        ids = sorted(set(go_ids))
        if not ids:
            return {}
        rows = self._fetch_all(
            "SELECT go_id, name FROM go_terms WHERE go_id IN (SELECT unnest(?::VARCHAR[]))",
            [ids],
        )
        return dict(rows)

    def term_statistics(self) -> list[tuple[int, str, int, float, int | None]]:
        """``(term_index, aspect, positive_count, information_content, depth)`` rows."""
        return self._fetch_all(
            "SELECT term_index, aspect, positive_count, information_content, depth "
            "FROM function_statistics ORDER BY term_index"
        )

    def row_taxa(self) -> dict[int, int | None]:
        return dict(
            self._fetch_all(
                "SELECT vector_row, organism_id FROM proteins WHERE vector_row IS NOT NULL"
            )
        )

    def row_sequence_hashes(self) -> list[tuple[int, str]]:
        return self._fetch_all(
            "SELECT vector_row, sequence_sha256 FROM proteins "
            "WHERE vector_row IS NOT NULL ORDER BY vector_row"
        )

    def accession_hashes(self) -> dict[str, str]:
        return dict(self._fetch_all("SELECT canonical_accession, sequence_sha256 FROM proteins"))

    def dataset_versions(self) -> list[tuple[str, ...]]:
        return self._fetch_all(
            "SELECT artifact, release_id, source_url, retrieved_at, sha256 "
            "FROM dataset_versions ORDER BY artifact"
        )

    def count(self, table: str) -> int:
        if table not in {"proteins", "annotations", "go_terms", "accession_aliases"}:
            raise ValueError(table)
        return int(self._fetch_all(f"SELECT count(*) FROM {table}")[0][0])
