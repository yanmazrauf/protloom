"""Offline CAFA5 partial-knowledge assessment on reviewed S. cerevisiae proteins."""

import argparse
import gzip
import hashlib
import json
import tarfile
from collections import defaultdict
from pathlib import Path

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
SNAPSHOT = ROOT / "snapshots/yeast"
OUTPUT = Path("results/cafa5")
# Earlier development, holdout and official-subset checks.
PILOTS = set(
    [
        "P53954",
        "P00950",
        "Q12172",
        "Q08162",
        "P53730",
        "P14741",
        "P00549",
        "P53769",
        "P46971",
        "P00924",
        "Q01846",
        "P34166",
        "Q12248",
        "P19263",
        "Q99383",
        "P17255",
        "P22219",
        "P38824",
        "P38736",
        "Q3E772",
        "P24869",
        "P35718",
        "P33301",
        "P12753",
        "Q07794",
        "P21192",
    ]
)
SIZE = 48


def prepare() -> None:
    if SNAPSHOT.exists():
        raise FileExistsError("Use a fresh directory for preparation")
    ROOT.mkdir(parents=True, exist_ok=True)
    fasta = ROOT / "yeast.fasta.gz"
    with gzip.open(SOURCE / "proteins.fasta.gz", "rb") as source, gzip.open(fasta, "wb") as out:
        keep = False
        for line in source:
            if line.startswith(b">"):
                keep = b" OX=559292 " in line
            if keep:
                out.write(line)
    ids = {r.accession for r in iter_fasta(fasta) if r.reviewed}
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
                if protein in ids:
                    store[protein].add(term)
        for name in ["go-basic.obo", "IA_t0.tsv"]:
            handle = archive.extractfile("full_evaluation/" + name)
            assert handle is not None
            (ROOT / name).write_bytes(handle.read())

    ontology = Ontology.from_obo(ROOT / "go-basic.obo")
    eligible_counts = {}
    for aspect in Aspect:
        eligible = {}
        for protein, labels in truth.items():
            if protein in PILOTS:
                continue
            visible = known[protein]
            novel = ontology.closure(labels) - ontology.closure(visible) - ROOTS
            terms = {t for t in novel if ontology.aspect(t) == aspect}
            if terms and any(ontology.aspect(t) == aspect for t in visible):
                eligible[protein] = terms
        eligible_counts[aspect.value] = len(eligible)
        targets = sorted(eligible, key=sample_key)[:SIZE]
        if len(targets) != SIZE:
            raise ValueError("Insufficient eligible targets")
        folder = ROOT / aspect.value
        write_pairs(folder / "known.tsv", {p: known[p] for p in targets})
        write_pairs(folder / "ground_truth.tsv", {p: eligible[p] for p in targets})
        (folder / "targets.tsv").write_text("\n".join(targets) + "\n", encoding="ascii")

    # Admit only dated reference rows whose protein-term pair was already known at t0.
    gaf = ROOT / "reference.gaf.gz"
    with gzip.open(SOURCE / "yeast.gaf.gz", "rt") as source_gaf, gzip.open(gaf, "wt") as dst:
        for row in source_gaf:
            if row.startswith("!"):
                continue
            fields = row.split("\t")
            if fields[4] in known.get(fields[1], set()) and "NOT" not in fields[3].split("|"):
                dst.write(row)
    release = uniprot_release(SOURCE / "reldate.txt") or "unknown"
    h5 = SOURCE / "per-protein.h5"
    files = [ARCHIVE, SOURCE / "proteins.fasta.gz", SOURCE / "yeast.gaf.gz", h5]
    records = [SourceRecord(name=p.name, sha256=sha256_file(p)) for p in files]
    sources = SourceFiles(fasta, [gaf], ROOT / "go-basic.obo", records, release)
    encoder = EncoderRecord(
        name="UniProt ProtT5-XL-U50", revision=release, fingerprint=PUBLISHED_FINGERPRINT
    )
    _, report = build_snapshot(
        ROOT,
        "yeast",
        "research",
        sources,
        lambda rows: H5Embeddings(h5).rows(r.accession for r in rows),
        encoder,
        MethodConfig(),
        cutoff="2023-01-01",
    )
    (ROOT / "eligible.json").write_text(json.dumps(eligible_counts), encoding="ascii")
    print(eligible_counts, report)


def sample_key(accession: str) -> str:
    return hashlib.sha256(f"protloom-cafa5-0:{accession}".encode()).hexdigest()


def config(aspect: Aspect) -> RunConfig:
    folder = ROOT / aspect.value
    return RunConfig(
        name=f"yeast-pk-{aspect.value}",
        snapshot=SNAPSHOT,
        targets=folder / "targets.tsv",
        known=folder / "known.tsv",
        ground_truth=folder / "ground_truth.tsv",
        information_accretion=ROOT / "IA_t0.tsv",
        output=OUTPUT / aspect.value,
        methods=["adaptive", "fixed", "knn_candidates", "knn", "frequency"],
        aspects=[aspect],
        model_dir=Path("models"),
        method={"model": {"n_estimators": 1}},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "MF", "BP", "CC"])
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
    else:
        run(config(Aspect(stage)))
