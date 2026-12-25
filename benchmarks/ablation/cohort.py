"""Build disjoint selection and test samples from the CAFA5 annotations."""

import csv
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import duckdb

from benchmarks.validation import cohort as validation
from protloom.data.preparation import iter_fasta
from protloom.engine.knowledge import visible_from_terms
from protloom.ontology import ROOTS, Aspect, Ontology
from research.cafa5 import ARCHIVE, SNAPSHOT, TAXA
from research.cafa5 import ROOT as CAFA

ROOT = Path("data/ablation")
DEST = Path(__file__).parent
CATEGORIES = {"NK": "no_knowledge", "LK": "limited", "PK": "partial"}


def previous_targets():
    ids = set()
    for folder in [validation.DEST, validation.EXCLUDED.parent]:
        ids.update((folder / "excluded.txt").read_text().split())
        with (folder / "targets.csv").open() as rows:
            ids.update(r["accession"] for r in csv.DictReader(rows))
    return ids


def read_labels(archive, name, eligible):
    labels = defaultdict(set)
    with archive.extractfile(f"full_evaluation/{name}.tsv") as rows:
        next(rows)
        for line in rows:
            p, t, _ = line.decode().split()
            if p in eligible:
                labels[p].add(t)
    return labels


def key(p):
    return hashlib.sha256(f"ablation:{p}".encode()).digest()


def sample(eligible, taxa, blocked, links):
    selected = []
    for (category, aspect), ids in eligible.items():
        groups = defaultdict(list)
        for p in sorted(ids, key=key):
            groups[taxa[p]].append(p)
        # Restart the taxon cycle after the first 60 as in the timed run.
        for limit in (60, 120):
            n = 0
            while n < limit:
                start = n
                for tax in sorted(groups):
                    while groups[tax] and n < limit:
                        p = groups[tax].pop()
                        if p in blocked:
                            continue
                        blocked.update(links[p])
                        split = (
                            "selection"
                            if int.from_bytes(hashlib.sha256(p.encode()).digest()) % 3 == 0
                            else "test"
                        )
                        selected.append((p, category, aspect, split))
                        n += 1
                        break
                if start == n:
                    break
    return selected


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    previous = previous_targets()
    with duckdb.connect(str(SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        rows = db.execute(
            "SELECT canonical_accession, organism_id, sequence FROM proteins "
            "WHERE vector_row IS NOT NULL AND length <= 4000"
        ).fetchall()
    seq = {p: s for p, _, s in rows}
    taxa = {p: t for p, t, _ in rows}
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    toi = set((CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    available = seq.keys() - previous
    eligible = defaultdict(dict)
    with tarfile.open(ARCHIVE) as archive:
        known = read_labels(archive, "known_t0", available)
        for category, name in CATEGORIES.items():
            truth = read_labels(archive, f"eval_terms_{name}_2025_03", available)
            by_group = defaultdict(dict)
            for p, terms in truth.items():
                if category == "NK" and p in known:
                    raise ValueError("No-knowledge target already annotated")
                visible = visible_from_terms(graph, known.get(p, ()))
                new = (graph.closure(terms) - visible.terms()) & toi
                for a in {graph.aspect(t) for t in new}:
                    if visible.category(a).value == category:
                        by_group[a, taxa[p]][p] = sorted(t for t in new if graph.aspect(t) == a)
            for a in Aspect:
                for tax in TAXA:
                    group = by_group[a, tax]
                    for p in sorted(group, key=key, reverse=True)[:100]:
                        eligible[category, a.value][p] = group[p]
    pool = set().union(*eligible.values())
    print(len(previous), len(pool), flush=True)
    database = {p: seq[p] for p in pool}
    for i, source in enumerate([validation.HISTORY, validation.SWISS]):
        for record in iter_fasta(source / "proteins.fasta.gz"):
            if record.accession in previous:
                database[f"prior{i}_{record.accession}"] = record.sequence
    prior = set(database) - pool
    if {p.split("_", 1)[1] for p in prior} != previous:
        raise ValueError("Missing previous sequences")
    validation.screen({"seq": database, "eligible": pool}, root=ROOT)
    identical = defaultdict(set)
    links = defaultdict(set)
    for p, s in database.items():
        identical[s].add(p)
    for p in pool:
        links[p].update(identical[database[p]] - {p})
    with (ROOT / "hits.tsv").open() as hits:
        for row in hits:
            p, q, *_ = row.split()
            if p != q:
                links[p].add(q)
                links[q].add(p)
    blocked = {p for p in pool if links[p] & prior}
    selected = sample(eligible, taxa, blocked, links)
    cases = []
    for p, category, a, split in selected:
        cases.append(
            dict(
                accession=p,
                organism=TAXA[taxa[p]],
                category=category,
                aspect=a,
                split=split,
                known=sorted(known.get(p, ())),
                truth=eligible[category, a][p],
            )
        )
    (ROOT / "cases.json").write_text(json.dumps(cases, sort_keys=True))
    print(
        len(cases),
        len({c["accession"] for c in cases}),
        Counter((c["category"], c["aspect"], c["split"]) for c in cases),
    )


if __name__ == "__main__":
    main()
