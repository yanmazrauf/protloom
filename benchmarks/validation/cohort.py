"""Independent temporal test with a sequence similarity exclusion applied before inference."""

import csv
import gzip
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from protloom.data.preparation import (
    H5Embeddings,
    SourceFiles,
    build_snapshot,
    iter_fasta,
    iter_gaf,
)
from protloom.data.snapshots import EncoderRecord, SourceRecord, sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError, is_policy_positive
from protloom.providers.prott5 import FINGERPRINT, ProtT5Encoder
from research.cafa5 import EXCLUDED
from research.temporal import SOURCES, SWISS, settings
from research.temporal import TAXA as DEVELOPMENT_TAXA

ROOT = Path("data/refresh")
HISTORY = Path("data/validation/history")
OUT = Path("results/refresh/current")
SNAPSHOT = ROOT / "snapshots/heldout"
DEST = Path(__file__).parent
CUTOFF = "2026-10-11"
LIMIT = 96
TAXA = {
    "arabidopsis": 3702,
    "chicken": 9031,
    "cow": 9913,
    "dicty": 44689,
    "dog": 9615,
    "fly": 7227,
    "human": 9606,
    "mouse": 10090,
    "pig": 9823,
    "rat": 10116,
    "worm": 6239,
    "yeast": 559292,
    "zebrafish": 7955,
}


def outcome_path(name):
    folder = SOURCES if name in DEVELOPMENT_TAXA else HISTORY.parent / "sources"
    return folder / f"{name}-after.gaf.gz"


def annotations(path, ids, ontology, release):
    with gzip.open(path, "rt", encoding="utf8") as handle:
        date = next(line.split()[1] for line in handle if line.startswith("!date-generated:"))
    if date != release:
        raise ValueError(f"Unexpected GOA release {date} in {path}")
    labels = defaultdict(set)
    for rec in iter_gaf(path, ids):
        if len(rec.date) != 8 or not rec.date.isdigit() or rec.date > release.replace("-", ""):
            continue
        if release > CUTOFF and rec.date <= CUTOFF.replace("-", ""):
            continue
        if not is_policy_positive(rec.evidence_code, rec.relation, rec.negated, "experimental"):
            continue
        try:
            term = ontology.canonical(rec.go_id)
        except OntologyError:
            continue
        if ontology.aspect(term) == Aspect.from_gaf(rec.aspect):
            labels[rec.accession].add(term)
    return labels


def collect():
    graph = Ontology.from_obo(SWISS / "go-basic.obo")
    ROOT.mkdir(parents=True, exist_ok=True)
    previous = set(EXCLUDED.read_text().split())
    with (EXCLUDED.parent / "targets.csv").open() as handle:
        previous.update(r["accession"] for r in csv.DictReader(handle))
    records = {
        r.accession: r
        for r in iter_fasta(HISTORY / "proteins.fasta.gz")
        if r.reviewed and (r.taxon_id in TAXA.values() or r.accession in previous)
    }
    prior_study = set((DEST / "excluded.txt").read_text().split())
    known, eligible, population = {}, {}, {}
    for name, taxon in TAXA.items():
        ids = {p for p, r in records.items() if r.taxon_id == taxon}
        july = annotations(HISTORY / f"{name}-before.gaf.gz", ids, graph, "2026-07-28")
        earlier = annotations(HISTORY / f"{name}-after.gaf.gz", set(july), graph, CUTOFF)
        later = annotations(outcome_path(name), set(july), graph, "2026-12-02")
        population.update(july)
        known.update({p: sorted(ts) for p, ts in earlier.items()})
        counts = Counter()
        for p in earlier.keys() & later.keys():
            if p in prior_study or len(records[p].sequence) > settings().limits.max_sequence_length:
                continue
            new = graph.closure(later[p]) - graph.closure(earlier[p] | july[p]) - ROOTS
            for aspect in {graph.aspect(t) for t in earlier[p]}:
                terms = sorted(t for t in new if graph.aspect(t) == aspect)
                if terms and p not in previous:
                    eligible.setdefault(p, {})[aspect.value] = terms
                    counts[aspect.value] += 1
        print(name, len(earlier), counts, flush=True)
    # Archived and later copies of earlier test sequences both enter the exclusion screen.
    seq = {p: records[p].sequence for p in population.keys() | (previous & records.keys())}
    taxon = {p: records[p].taxon_id for p in population}
    cache = []
    for r in iter_fasta(SWISS / "proteins.fasta.gz"):
        p = r.accession
        if p in previous and seq.get(p) != r.sequence:
            seq["old_" + p] = r.sequence
            previous.add("old_" + p)
        if p in population and seq[p] == r.sequence:
            cache.append(p)
    data = dict(
        known=known,
        eligible=eligible,
        taxon=taxon,
        previous=sorted((previous & seq.keys()) | prior_study),
        seq=seq,
        cache=cache,
    )
    (ROOT / "pool.json").write_text(json.dumps(data, sort_keys=True))
    print("Pool", len(eligible), len(known), len(cache), flush=True)


def fasta(path, ids, seq):
    with path.open("w", encoding="ascii", newline="\n") as out:
        for p in sorted(ids):
            out.write(f">{p}\n{seq[p]}\n")


def screen(pool, root=ROOT):
    diamond = shutil.which("diamond") or str(HISTORY.parent / "diamond.exe")
    db = root / "pool.fa"
    query = root / "eligible.fa"
    fasta(db, pool["seq"], pool["seq"])
    fasta(query, pool["eligible"], pool["seq"])
    make = [diamond, "makedb", "--in", str(db), "--db", str(root / "pool")]
    align = [diamond, "blastp", "-q", str(query), "-d", str(root / "pool")]
    limits = "--very-sensitive --max-target-seqs 0 --evalue 0.001 --id 30"
    coverage = "--query-cover 70 --subject-cover 70"
    columns = "--outfmt 6 qseqid sseqid pident qcovhsp scovhsp evalue"
    subprocess.run([*make, "--threads", "4"], check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [
            *align,
            *limits.split(),
            *coverage.split(),
            *columns.split(),
            "--threads",
            "4",
            "-o",
            str(root / "hits.tsv"),
        ],
        check=True,
    )


def select(pool, hits):
    matches = defaultdict(set)
    duplicates = defaultdict(set)
    for p, s in pool["seq"].items():
        duplicates[s].add(p)
    for p in pool["eligible"]:
        matches[p].update(duplicates[pool["seq"][p]])
    for line in hits:
        p, q, *_ = line.split()
        matches[p].add(q)
        matches[q].add(p)
    previous = set(pool["previous"])
    chosen = {}
    blocked = set()
    for aspect in Aspect:
        groups = defaultdict(list)
        for p, labels in pool["eligible"].items():
            if aspect.value in labels and not matches[p] & previous:
                groups[pool["taxon"][p]].append(p)
        for group in groups.values():
            group.sort(key=lambda p: hashlib.sha256(f"validation:{p}".encode()).digest())
        n = 0
        while n < LIMIT:
            start = n
            for tax in sorted(groups):
                while groups[tax] and n < LIMIT:
                    p = groups[tax].pop()
                    if p in blocked and p not in chosen:
                        continue
                    chosen.setdefault(p, {})[aspect.value] = pool["eligible"][p][aspect.value]
                    blocked.update(matches[p])
                    n += 1
                    break
            if start == n:
                break
        if not n:
            raise ValueError(f"Empty {aspect} test set")
    return chosen, set(pool["known"]) - blocked


def families(pool):
    pfam = defaultdict(set)
    with gzip.open(HISTORY / "uniprot_sprot.dat.gz", "rb") as rows:
        acc = None
        for row in rows:
            if row.startswith(b"ID   "):
                acc = None
            elif acc is None and row.startswith(b"AC   "):
                acc = row.split(b";", 1)[0][5:].decode()
            elif row.startswith(b"DR   Pfam; ") and acc in pool["seq"]:
                pfam[acc].add(row.split(b";")[1].strip().decode())
    return {p: sorted(v) for p, v in pfam.items() if v}


def split_families(pool, chosen, reference, pfam):
    prior = {f for p in pool["previous"] for f in pfam.get(p.removeprefix("old_"), [])}
    held = {f for p in chosen for f in pfam.get(p, [])}
    novel = {p for p in chosen if pfam.get(p) and not prior.intersection(pfam[p])}
    disjoint = {p for p in reference if not held.intersection(pfam.get(p, []))}
    limit = settings().limits.max_sequence_length
    filtered = {p for p in disjoint if len(pool["seq"][p]) <= limit}
    if any(len(pool["seq"][p]) > limit for p in chosen):
        raise ValueError("Query exceeds sequence length limit")
    return dict(
        targets=chosen,
        reference=sorted(filtered),
        novel=sorted(novel),
        pfam={p: pfam.get(p, []) for p in chosen},
        after_alignment=len(reference),
        after_family=len(disjoint),
    )


def prepare():
    collect()
    pool = json.loads((ROOT / "pool.json").read_text())
    screen(pool)
    with (ROOT / "hits.tsv").open() as hits:
        chosen, reference = select(pool, hits)
    fasta(ROOT / "targets.fa", chosen, pool["seq"])
    (ROOT / "holdout.json").write_text(
        json.dumps(split_families(pool, chosen, reference, families(pool)), sort_keys=True)
    )
    print("Selected", len(chosen), "targets", flush=True)


def vectors(pool, ids):
    ids = set(ids)
    cache = H5Embeddings(SWISS / "per-protein.h5").load(sorted(ids.intersection(pool["cache"])))
    missing = sorted(ids - cache.keys(), key=lambda p: (len(pool["seq"][p]), p))
    print("Unchanged vectors", len(cache), "local encodings", len(missing), flush=True)
    if missing:
        encoder = ProtT5Encoder(Path("models/prott5"), device="cpu")
        encoder.model.half()
        for i in range(0, len(missing), 2):
            batch = missing[i : i + 2]
            seqs = [pool["seq"][p] for p in batch]
            x = encoder.encode(seqs, max_length=settings().limits.max_sequence_length, batch_size=1)
            cache.update(zip(batch, x, strict=True))
            if i % 4 == 0:
                print("Encoded", i + len(batch), flush=True)
    return cache, missing


def build():
    pool = json.loads((ROOT / "pool.json").read_text())
    data = json.loads((ROOT / "holdout.json").read_text())
    targets, reference = data["targets"], set(data["reference"])
    print(Counter(a for labels in targets.values() for a in labels), len(reference), flush=True)
    vectors_by_id, missing = vectors(pool, reference.union(targets))
    (ROOT / "encoded.txt").write_text("\n".join(sorted(missing)) + "\n")
    np.savez(ROOT / "query.npz", **{p: vectors_by_id[p] for p in targets})
    fasta_path = ROOT / "reference.fa"
    with (
        gzip.open(HISTORY / "proteins.fasta.gz", "rt", encoding="utf8") as src,
        fasta_path.open("w", encoding="utf8") as dst,
    ):
        keep = False
        for line in src:
            if line.startswith(">"):
                keep = line.split("|")[1] in reference
            if keep:
                dst.write(line)
    gaf = sorted(HISTORY.glob("*-after.gaf.gz"))
    records = [
        SourceRecord(name=p.name, sha256=sha256_file(p))
        for p in [HISTORY / "proteins.fasta.gz", *gaf]
    ]
    filtered = ROOT / "reference.gaf.gz"
    with gzip.open(filtered, "wt", encoding="utf8") as dst:
        for path in gaf:
            with gzip.open(path, "rt", encoding="utf8") as rows:
                for line in rows:
                    if line.startswith("!"):
                        continue
                    fields = line.split("\t")
                    if fields[1] in reference and (
                        "NOT" in fields[3].split("|")
                        or is_policy_positive(fields[6], fields[3], False, "experimental")
                    ):
                        dst.write(line)
    sources = SourceFiles(fasta_path, [filtered], SWISS / "go-basic.obo", records, "2026_02")
    encoder = EncoderRecord(
        name="ProtT5-XL-U50", revision="2026_02 sequences", fingerprint=FINGERPRINT
    )
    build_snapshot(
        ROOT,
        SNAPSHOT.name,
        "research",
        sources,
        lambda rows: ((r.accession, vectors_by_id[r.accession]) for r in rows),
        encoder,
        settings(),
        cutoff=CUTOFF,
    )


if __name__ == "__main__":
    prepare()
    build()
