"""Deterministic synthetic fixture: a small GO-like ontology, protein families, GAF
annotations and embeddings written in the *official file formats*, then built with the
production preparation code.

Fixture snapshots have ``kind = "synthetic_fixture"``; they demonstrate wiring and
leakage behavior only and carry no biological meaning. All non-root term IDs are in the
unused ``GO:99xxxxx`` range and the organism is labeled as synthetic.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import h5py
import numpy as np

from protloom.config import MethodConfig
from protloom.data.preparation import BuildReport, SourceFiles, build_snapshot
from protloom.data.snapshots import EncoderRecord, SnapshotKind, SourceRecord, publish
from protloom.ontology import Aspect

FIXTURE_ORGANISM = "Synthetic fixture organism"
_EXPERIMENTAL = ["IDA", "IMP", "IPI", "IGI", "EXP", "IEP", "HDA"]
_AMINO = np.array(list("ACDEFGHIKLMNPQRSTVWY"))


def fixture_terms() -> dict[Aspect, list[tuple[str, str, int]]]:
    """``(go_id, parent, level)`` per aspect: root → 4 → 12 → 24 terms."""
    out: dict[Aspect, list[tuple[str, str, int]]] = {}
    offset = {Aspect.MF: 9900000, Aspect.BP: 9910000, Aspect.CC: 9920000}
    for aspect in Aspect:
        n = offset[aspect]
        terms: list[tuple[str, str, int]] = []
        level1 = []
        for _ in range(4):
            n += 1
            level1.append(f"GO:{n:07d}")
            terms.append((level1[-1], aspect.root, 1))
        level2 = []
        for parent in level1:
            for _ in range(3):
                n += 1
                level2.append(f"GO:{n:07d}")
                terms.append((level2[-1], parent, 2))
        for parent in level2:
            for _ in range(2):
                n += 1
                terms.append((f"GO:{n:07d}", parent, 3))
        out[aspect] = terms
    return out


def write_obo(path: Path) -> None:
    lines = ["format-version: 1.2", "data-version: synthetic/2026-01-01", ""]
    for aspect, terms in fixture_terms().items():
        lines += [
            "[Term]",
            f"id: {aspect.root}",
            f"name: {aspect.namespace}",
            f"namespace: {aspect.namespace}",
            "",
        ]
        for i, (go_id, parent, level) in enumerate(terms):
            lines += [
                "[Term]",
                f"id: {go_id}",
                f"name: synthetic {aspect.value} term {i} (level {level})",
                f"namespace: {aspect.namespace}",
                'def: "Synthetic fixture term." [PROTLOOM:fixture]',
                f"is_a: {parent}",
            ]
            if aspect == Aspect.BP and level == 3 and i % 5 == 0:
                lines.append(f"relationship: part_of {terms[(i + 7) % 4][0]}")
            if aspect == Aspect.MF and level == 2 and i % 4 == 0:
                lines.append(f"relationship: regulates {terms[0][0]}")
            if go_id.endswith("01"):
                lines.append(f"alt_id: GO:{int(go_id[3:]) + 5000:07d}")
            lines.append("")
    lines += [
        "[Term]",
        "id: GO:9990001",
        "name: obsolete replaced term",
        "namespace: molecular_function",
        "is_obsolete: true",
        f"replaced_by: {fixture_terms()[Aspect.MF][-1][0]}",
        "",
        "[Term]",
        "id: GO:9990002",
        "name: obsolete ambiguous term",
        "namespace: molecular_function",
        "is_obsolete: true",
        "consider: GO:9900001",
        "consider: GO:9900002",
        "",
        "[Typedef]",
        "id: part_of",
        "name: part of",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def fixture_accession(i: int) -> str:
    return f"X0S{i:03d}"


def write_fixture_sources(
    directory: Path, n_families: int = 20, per_family: int = 20, seed: int = 7
) -> SourceFiles:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    terms = fixture_terms()
    leaves = {a: [t for t, _, lvl in v if lvl == 3] for a, v in terms.items()}
    write_obo(directory / "go-basic.obo")

    fasta: list[str] = []
    gaf = ["!gaf-version: 2.2"]
    vectors: dict[str, np.ndarray] = {}
    dim = 1024
    centers = rng.normal(size=(n_families, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    compositions = rng.dirichlet(np.ones(20) * 2, size=n_families)
    family_terms = {
        f: {a: list(rng.choice(leaves[a], size=2, replace=False)) for a in Aspect}
        for f in range(n_families)
    }
    sequences: list[str] = []
    for i in range(n_families * per_family):
        family = i // per_family
        acc = fixture_accession(i)
        if i == 1:
            seq = sequences[0]  # identical sequence under a second accession
        else:
            length = int(rng.integers(60, 400))
            seq = "".join(rng.choice(_AMINO, size=length, p=compositions[family]))
        sequences.append(seq)
        fasta.append(
            f">sp|{acc}|SYN{i}_FIXTR Synthetic protein {i} OS={FIXTURE_ORGANISM} "
            f"OX=0 GN=syn{i} PE=1 SV=1"
        )
        fasta += [seq[j : j + 60] for j in range(0, len(seq), 60)]
        vec = centers[family] + rng.normal(scale=0.02, size=dim)
        if i == 1:
            vec = vectors[fixture_accession(0)].astype(np.float64)
        if i == 2:
            vec[0] = np.nan  # invalid vector: must be rejected
        if i != 3:  # missing embedding: reported as coverage loss
            vectors[acc] = vec.astype(np.float32)
        for aspect in Aspect:
            assigned = [t for t in family_terms[family][aspect] if rng.random() < 0.75]
            if rng.random() < 0.15:
                assigned.append(str(rng.choice(leaves[aspect])))
            for go_id in dict.fromkeys(assigned):
                code = str(rng.choice(_EXPERIMENTAL)) if rng.random() > 0.15 else "IEA"
                year = int(rng.integers(2012, 2025))
                gaf.append(_gaf_line(acc, i, go_id, code, aspect, year))
    # Deliberate edge cases.
    first_mf = terms[Aspect.MF][-1][0]
    gaf.append(_gaf_line(fixture_accession(5), 5, first_mf, "IDA", Aspect.MF, 2020, negated=True))
    gaf.append(_gaf_line(fixture_accession(6), 6, "GO:9990001", "IMP", Aspect.MF, 2019))
    gaf.append(_gaf_line(fixture_accession(7), 7, "GO:9990002", "IMP", Aspect.MF, 2019))
    gaf.append(
        _gaf_line(
            fixture_accession(8),
            8,
            leaves[Aspect.CC][0],
            "IDA",
            Aspect.CC,
            2018,
            relation="colocalizes_with",
        )
    )
    gaf.append(_gaf_line(fixture_accession(9), 9, leaves[Aspect.BP][0], "ND", Aspect.BP, 2018))

    with gzip.open(directory / "proteins.fasta.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(fasta) + "\n")
    with gzip.open(directory / "annotations.gaf.gz", "wt", encoding="utf-8") as handle:
        handle.write("\n".join(gaf) + "\n")
    with h5py.File(directory / "per-protein.h5", "w") as handle:
        for acc, vec in vectors.items():
            handle.create_dataset(acc, data=vec)
    return SourceFiles(
        fasta=directory / "proteins.fasta.gz",
        gaf=[directory / "annotations.gaf.gz"],
        obo=directory / "go-basic.obo",
        records=[
            SourceRecord(
                name="synthetic-fixture", release="fixture-v1", url=None, retrieved_at=None
            )
        ],
        uniprot_release="fixture-v1",
    )


def _gaf_line(
    acc: str,
    i: int,
    go_id: str,
    code: str,
    aspect: Aspect,
    year: int,
    negated: bool = False,
    relation: str | None = None,
) -> str:
    rel = (
        relation
        or {Aspect.MF: "enables", Aspect.BP: "involved_in", Aspect.CC: "located_in"}[aspect]
    )
    qualifier = f"NOT|{rel}" if negated else rel
    gaf_aspect = {Aspect.MF: "F", Aspect.BP: "P", Aspect.CC: "C"}[aspect]
    return "\t".join(
        [
            "UniProtKB",
            acc,
            f"syn{i}",
            qualifier,
            go_id,
            f"PMID:{10000 + i}",
            code,
            "",
            gaf_aspect,
            f"Synthetic protein {i}",
            "",
            "protein",
            "taxon:0",
            f"{year}0101",
            "PROTLOOM",
            "",
            "",
        ]
    )


FIXTURE_ENCODER = EncoderRecord(
    name="synthetic-fixture-vectors",
    revision="fixture-v1",
    fingerprint="synthetic-fixture-v1",
    compatibility="not applicable (synthetic)",
)


def build_fixture_snapshot(
    root: Path,
    snapshot_id: str = "synthetic-fixture",
    method: MethodConfig | None = None,
    cutoff: str | None = None,
    kind: SnapshotKind = "synthetic_fixture",
) -> tuple[Path, BuildReport]:
    from protloom.data.preparation import H5Embeddings

    method = method or MethodConfig()
    sources = write_fixture_sources(root / "fixture-sources")
    h5 = H5Embeddings(root / "fixture-sources" / "per-protein.h5")
    return build_snapshot(
        root,
        snapshot_id,
        kind,
        sources,
        lambda records: h5.load(r.accession for r in records),
        FIXTURE_ENCODER,
        method,
        cutoff=cutoff,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot-id", default="synthetic-fixture")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    snapshot, _ = build_fixture_snapshot(args.root, args.snapshot_id)
    if args.publish:
        publish(args.root, snapshot.name)
    print(snapshot)


if __name__ == "__main__":
    main()
