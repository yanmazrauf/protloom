"""Evaluate the production method against a later, separately released GOA snapshot."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import duckdb

from protloom.config import MethodConfig
from protloom.data.preparation import (
    PUBLISHED_FINGERPRINT,
    H5Embeddings,
    SourceFiles,
    build_snapshot,
    iter_gaf,
    uniprot_release,
)
from protloom.data.snapshots import EncoderRecord, SourceRecord, sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError, is_policy_positive
from research.datasets.benchmark import write_pairs
from research.runner import RunConfig, run

ROOT = Path("data/temporal")
SOURCES = ROOT / "sources"
SWISS = Path("data/sources/swissprot-curated")
OUTPUT = Path("results/temporal")
CUTOFF = "2026-11-04"
END = "2026-12-02"
SNAPSHOT = ROOT / "snapshots" / CUTOFF
TAXA = {"human": 9606, "mouse": 10090, "rat": 10116, "yeast": 559292}
LIMIT = 64  # per organism and aspect, before inference


def settings() -> MethodConfig:
    method = MethodConfig.from_toml(Path("configs/method.toml"))
    if method.model.n_estimators != 8 or method.context.policy != "adaptive":
        raise ValueError("Production configuration changed")
    return method


def dated_gaf(name: str, period: str) -> tuple[Path, str]:
    path = SOURCES / f"{name}-{period}.gaf.gz"
    with gzip.open(path, "rt", encoding="utf8") as rows:
        for row in rows:
            if row.startswith("!date-generated:"):
                date = row.split()[1]
                if (period == "before" and date <= CUTOFF) or (period == "after" and date == END):
                    return path, date
                break
    raise ValueError(f"Unexpected archive date in {path}")


def prepare() -> None:
    """Read only pre-cutoff sources. The later archive is opened in a separate step."""
    method = settings()
    release = uniprot_release(SWISS / "reldate.txt")
    if release != "2026_04":
        raise ValueError("Expected Swiss-Prot 2026_04")
    fasta = ROOT / "reviewed.fasta.gz"
    species = tuple(f" OX={t} ".encode() for t in TAXA.values())
    full = SWISS / "proteins.fasta.gz"
    with gzip.open(full, "rb") as src, gzip.open(fasta, "wb") as dst:
        keep = False
        for line in src:
            if line.startswith(b">"):
                keep = any(t in line for t in species)
            if keep:
                dst.write(line)
    h5 = SWISS / "per-protein.h5"
    records = [
        SourceRecord(name=p.name, release=release, sha256=sha256_file(p)) for p in (full, h5)
    ]
    gaf = ROOT / "reference.gaf.gz"
    with gzip.open(gaf, "wt", encoding="utf8") as dst:
        for name in TAXA:
            path, date = dated_gaf(name, "before")
            records.append(SourceRecord(name=path.name, release=date, sha256=sha256_file(path)))
            with gzip.open(path, "rt", encoding="utf8") as rows:
                for row in rows:
                    if row.startswith("!"):
                        continue
                    fields = row.split("\t")
                    if "NOT" in fields[3].split("|") or is_policy_positive(
                        fields[6], fields[3], False, method.evidence.positive_policy
                    ):
                        dst.write(row)
    sources = SourceFiles(fasta, [gaf], SWISS / "go-basic.obo", records, release)
    encoder = EncoderRecord(
        name="UniProt ProtT5-XL-U50", revision=release, fingerprint=PUBLISHED_FINGERPRINT
    )
    _, report = build_snapshot(
        ROOT,
        CUTOFF,
        "research",
        sources,
        lambda rows: H5Embeddings(h5).rows(r.accession for r in rows),
        encoder,
        method,
        cutoff=CUTOFF,
    )
    print(report)


def future_terms(path: Path, accessions: set[str], ontology: Ontology) -> dict[str, set[str]]:
    terms: dict[str, set[str]] = defaultdict(set)
    for rec in iter_gaf(path, accessions):
        if len(rec.date) != 8 or not rec.date.isdigit():
            continue
        if not CUTOFF.replace("-", "") < rec.date <= END.replace("-", ""):
            continue
        if not is_policy_positive(rec.evidence_code, rec.relation, rec.negated, "experimental"):
            continue
        try:
            term = ontology.canonical(rec.go_id)
        except OntologyError:
            continue
        if ontology.aspect(term) == Aspect.from_gaf(rec.aspect):
            terms[rec.accession].add(term)
    return terms


def cohort() -> None:
    manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
    if (
        manifest["cutoff"] != CUTOFF
        or manifest["build_parameters"]["method_fingerprint"] != settings().fingerprint()
    ):
        raise ValueError("Reference does not match the frozen cutoff and method")
    ontology = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    with duckdb.connect(str(SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        proteins = dict(
            db.execute("SELECT canonical_accession,organism_id FROM proteins").fetchall()
        )
        known: dict[str, set[str]] = defaultdict(set)
        for p, term in db.execute(
            "SELECT canonical_accession,go_id FROM proteins JOIN annotations USING(protein_id) "
            "WHERE policy_positive"
        ).fetchall():
            known[p].add(term)
    selected: dict[Aspect, dict[str, set[str]]] = {a: {} for a in Aspect}
    metadata = {}
    for name, taxon in TAXA.items():
        path, date = dated_gaf(name, "after")
        future = future_terms(path, {p for p, t in proteins.items() if t == taxon}, ontology)
        counts = {}
        for aspect in Aspect:
            eligible = {}
            for p, terms in future.items():
                if not any(ontology.aspect(t) == aspect for t in known[p]):
                    continue
                new = terms - ontology.closure(known[p]) - ROOTS
                labels = {t for t in new if ontology.aspect(t) == aspect}
                if labels:
                    eligible[p] = labels
            counts[aspect.value] = len(eligible)
            ids = sorted(
                eligible, key=lambda p: hashlib.sha256(f"temporal-0:{p}".encode()).digest()
            )
            selected[aspect].update({p: eligible[p] for p in ids[:LIMIT]})
        metadata[name] = dict(date=date, sha256=sha256_file(path), eligible=counts)
    for aspect, truth in selected.items():
        folder = ROOT / aspect.value
        write_pairs(folder / "ground_truth.tsv", truth)
        write_pairs(folder / "known.tsv", {p: known[p] for p in truth})
        (folder / "targets.tsv").write_text("".join(p + "\n" for p in sorted(truth)))
    (ROOT / "cohort.json").write_text(json.dumps(metadata, indent=2))
    print(metadata)


def config(aspect: Aspect) -> RunConfig:
    folder = ROOT / aspect.value
    return RunConfig(
        name=f"temporal-{aspect.value}",
        snapshot=SNAPSHOT,
        targets=folder / "targets.tsv",
        known=folder / "known.tsv",
        ground_truth=folder / "ground_truth.tsv",
        output=OUTPUT / aspect.value,
        aspects=[aspect],
        methods=["adaptive", "knn", "frequency"],
        model_dir=Path("models"),
        method=settings().model_dump(mode="json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "cohort", "MF", "BP", "CC"])
    step = parser.parse_args().step
    if step == "prepare":
        prepare()
    elif step == "cohort":
        cohort()
    else:
        run(config(Aspect(step)))
