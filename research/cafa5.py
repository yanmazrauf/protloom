"""Offline CAFA5 partial-knowledge assessment across four organisms."""

import argparse
import gzip
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import h5py

from protloom.config import MethodConfig
from protloom.data.preparation import (
    PUBLISHED_FINGERPRINT,
    H5Embeddings,
    SourceFiles,
    build_snapshot,
    iter_fasta,
    uniprot_release,
)
from protloom.data.snapshots import EncoderRecord, SourceRecord, sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology
from research.datasets.benchmark import write_pairs
from research.runner import RunConfig, run

ROOT = Path("data/cafa5")
SOURCE = Path("data/sources/swissprot-curated")
ARCHIVE = Path("data/verification/cafa5-official-22381862/full_evaluation.tar.gz")
TAXA = {9606: "human", 10090: "mouse", 10116: "rat", 559292: "yeast"}
GAF = [Path(f"data/temporal/sources/{name}-after.gaf.gz") for name in TAXA.values()]
SNAPSHOT = ROOT / "snapshots/multispecies"
OUTPUT = Path("results/cafa5-multispecies")
COHORT = ROOT / "multispecies"
EXCLUDED = Path(__file__).resolve().parents[1] / "benchmarks/cafa5/excluded.txt"
PER_TAXON = 64
SIZE = PER_TAXON * len(TAXA)


def prepare() -> None:
    if SNAPSHOT.exists():
        raise FileExistsError("Use a fresh directory for preparation")
    ROOT.mkdir(parents=True, exist_ok=True)
    fasta = ROOT / "multispecies.fasta.gz"
    tags = tuple(f" OX={taxon} ".encode() for taxon in TAXA)
    with gzip.open(SOURCE / "proteins.fasta.gz", "rb") as source, gzip.open(fasta, "wb") as out:
        keep = False
        for line in source:
            if line.startswith(b">"):
                keep = any(tag in line for tag in tags)
            if keep:
                out.write(line)
    proteins = {
        r.accession: (r.taxon_id, hashlib.sha256(r.sequence.encode()).hexdigest())
        for r in iter_fasta(fasta)
        if r.reviewed and r.taxon_id in TAXA
    }
    known = cohort(proteins)
    gaf = ROOT / "multispecies.gaf.gz"
    with gzip.open(gaf, "wt") as dst:
        for path in GAF:
            with gzip.open(path, "rt") as source_gaf:
                for row in source_gaf:
                    if row.startswith("!"):
                        continue
                    fields = row.split("\t")
                    if fields[4] in known.get(fields[1], set()) and "NOT" not in fields[3].split(
                        "|"
                    ):
                        dst.write(row)
    release = uniprot_release(SOURCE / "reldate.txt") or "unknown"
    h5 = SOURCE / "per-protein.h5"
    files = [ARCHIVE, SOURCE / "proteins.fasta.gz", *GAF, h5]
    records = [SourceRecord(name=p.name, sha256=sha256_file(p)) for p in files]
    sources = SourceFiles(fasta, [gaf], ROOT / "go-basic.obo", records, release)
    encoder = EncoderRecord(
        name="UniProt ProtT5-XL-U50", revision=release, fingerprint=PUBLISHED_FINGERPRINT
    )
    _, report = build_snapshot(
        ROOT,
        SNAPSHOT.name,
        "research",
        sources,
        lambda rows: H5Embeddings(h5).rows(r.accession for r in rows),
        encoder,
        MethodConfig(),
        cutoff="2023-01-01",
    )
    print(report)


def cohort(proteins: dict[str, tuple[int, str]]) -> dict[str, set[str]]:
    known: dict[str, set[str]] = defaultdict(set)
    truth: dict[str, set[str]] = defaultdict(set)
    with tarfile.open(ARCHIVE) as archive:
        for name, store in [
            ("known_t0.tsv", known),
            ("eval_terms_partial_2025_03.tsv", truth),
        ]:
            handle = archive.extractfile("full_evaluation/" + name)
            assert handle is not None
            for line in handle:
                protein, term, _ = line.decode().split()
                if protein in proteins:
                    store[protein].add(term)
        for name in ["go-basic.obo", "IA_t0.tsv", "toi_2025_03.tsv"]:
            handle = archive.extractfile("full_evaluation/" + name)
            assert handle is not None
            (ROOT / name).write_bytes(handle.read())

    ontology = Ontology.from_obo(ROOT / "go-basic.obo")
    excluded = set(EXCLUDED.read_text().split())
    blocked = {digest for p, (_, digest) in proteins.items() if p in excluded}
    with h5py.File(SOURCE / "per-protein.h5", "r") as vectors:
        available = {
            p for p in truth if p not in excluded and proteins[p][1] not in blocked and p in vectors
        }
    toi = set((ROOT / "toi_2025_03.tsv").read_text().split())
    eligible_counts = {}
    for aspect in Aspect:
        eligible = {}
        for protein, labels in truth.items():
            if protein not in available:
                continue
            visible = known[protein]
            novel = ontology.closure(labels) - ontology.closure(visible) - ROOTS
            terms = {t for t in novel & toi if ontology.aspect(t) == aspect}
            if terms and any(ontology.aspect(t) == aspect for t in visible):
                eligible[protein] = terms
        counts = {}
        targets = []
        seen = set()
        for taxon, name in TAXA.items():
            pool = [p for p in eligible if proteins[p][0] == taxon]
            counts[name] = len(pool)
            selected = []
            for p in sorted(pool, key=sample_key):
                digest = proteins[p][1]
                if digest not in seen:
                    selected.append(p)
                    seen.add(digest)
                if len(selected) == PER_TAXON:
                    break
            if len(selected) != PER_TAXON:
                raise ValueError(f"Insufficient eligible {name} targets in {aspect}")
            targets.extend(selected)
        eligible_counts[aspect.value] = counts
        folder = COHORT / aspect.value
        write_pairs(folder / "known.tsv", {p: known[p] for p in targets})
        write_pairs(folder / "ground_truth.tsv", {p: eligible[p] for p in targets})
        (folder / "targets.tsv").write_text("\n".join(targets) + "\n", encoding="ascii")

    (COHORT / "eligible.json").write_text(json.dumps(eligible_counts), encoding="ascii")
    print(eligible_counts)
    return known


def sample_key(accession: str) -> str:
    return hashlib.sha256(f"protloom-multispecies-pk:{accession}".encode()).hexdigest()


def config(aspect: Aspect) -> RunConfig:
    folder = COHORT / aspect.value
    return RunConfig(
        name=f"multispecies-pk-{aspect.value}",
        snapshot=SNAPSHOT,
        targets=folder / "targets.tsv",
        known=folder / "known.tsv",
        ground_truth=folder / "ground_truth.tsv",
        information_accretion=ROOT / "IA_t0.tsv",
        output=OUTPUT / aspect.value,
        methods=["adaptive", "knn", "frequency"],
        aspects=[aspect],
        model_dir=Path("models"),
        method=MethodConfig.from_toml(Path("configs/method.toml")).model_dump(mode="json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "MF", "BP", "CC"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        run(config(Aspect(stage)))
