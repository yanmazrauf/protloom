"""Freeze the test cohort before running any of the predictors."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

from protloom.data.snapshots import Snapshot, sha256_file
from protloom.ontology import ROOTS, Aspect, EvidenceGroup, OntologyError, evidence_group

ROOT = Path("data/prospective")
DEST = Path(__file__).parent
BUNDLE = Path("deployment/model-manifest.json")
META = json.loads(BUNDLE.read_text())
REFERENCE = ROOT / "snapshots" / META["snapshot"]
BASELINES = dict(
    human=238,
    mouse=224,
    rat=224,
    cow=201,
    zebrafish=211,
    chicken=208,
    arabidopsis=211,
    fly=139,
    worm=139,
    dog=138,
    pig=139,
    dicty=139,
)


# fmt: off
HOLDOUT = [
    "ANOCA", "BRACM", "BRADI", "BRAFL", "CAEBR", "CHLRE", "CIOIN", "DAPPU", "FELCA", "GORGO",
    "GOSHI", "HELAN", "HORSE", "JUGRE", "KLENI", "LACSA", "LEPOC", "MACMU", "MAIZE", "MANES",
    "MARPO", "MEDTR", "MONDO", "NELNU", "NEMVE", "NEUCR", "ORNAN", "ORYLA", "ORYSJ", "PANTR",
    "PHYPA", "POPTR", "PRIPA", "PRUPE", "SOLLC", "SORBI", "SOYBN", "SPIOL", "STRPU", "THAPS",
    "THECC", "TOBAC", "VITVI", "WHEAT", "XENLA", "XENTR", "YARLI",
]
# fmt: on


def panels():
    yield "pombe", "pom0.gz", "pom.gz", "20261203", "20261229"
    for name, n in BASELINES.items():
        yield name, f"goa_{name}.gaf.{n}.gz", f"{name}.gaf.gz", "20260805", "20261201"

    for name in HOLDOUT:
        yield name, f"{name}-2026-07-27.gz", f"{name}-2026-12-01.gz", "20260805", "20261201"


def records(file, mapping, graph, audit):
    with gzip.open(ROOT / "gaf" / file, "rt", encoding="utf8") as lines:
        for line in lines:
            if line.startswith("!"):
                continue
            f = line.rstrip("\n").split("\t")
            if "NOT" in f[3] or evidence_group(f[6]) != EvidenceGroup.EXPERIMENTAL:
                continue
            accession = mapping.get(f[1]) if mapping is not None else f[1]
            if not accession or (mapping is None and f[0] != "UniProtKB"):
                continue
            try:
                term = graph.canonical(f[4])
            except OntologyError:
                audit["unmapped_records"] += 1
                continue
            if term not in ROOTS and graph.aspect(term) == Aspect.from_gaf(f[8]):
                yield accession, term, f[13], f[5], f[6], int(f[12].split("|")[0].split(":")[1])


def category(graph, terms, aspect):
    if not terms:
        return "NK"
    return "PK" if any(graph.aspect(t) == aspect for t in terms) else "LK"


def build(snapshot, con):
    graph = snapshot.ontology
    mapping = dict(line.split("\t")[:2] for line in (ROOT / "gaf/pom.tsv").read_text().splitlines())
    rows = {
        acc: (row, taxon, n)
        for acc, row, taxon, n in con.execute("""
        select canonical_accession, vector_row, organism_id,
               count(*) over (partition by sequence_sha256)
        from proteins where vector_row is not null
    """).fetchall()
    }
    cases = []
    audit = Counter()
    seen = set()
    excluded = set((DEST / "excluded.txt").read_text().split())
    for name, old, new, cutoff, end in panels():
        ids = mapping if name == "pombe" else None
        old_terms = defaultdict(set)
        candidates = defaultdict(list)
        for acc, term, date, ref, code, taxon in records(new, ids, graph, audit):
            if acc not in rows:
                continue
            if rows[acc][1] != taxon and not (
                name == "pombe" and rows[acc][1] == 284812 and taxon == 4896
            ):
                audit["taxon_mismatch"] += 1
                continue
            if date <= cutoff:
                old_terms[acc].add(term)
            elif date <= end:
                candidates[acc].append((term, date, ref, code))
        for acc, term, *_ in records(old, ids, graph, audit):
            if acc in candidates:
                old_terms[acc].add(term)
        start = len(cases)
        for acc, evidence in sorted(candidates.items()):
            row, _, count = rows[acc]
            if count != 1:
                audit["nonunique_sequences"] += 1
                continue
            known = set(snapshot.term_ids[snapshot.labels.propagated[row].indices].tolist()) - ROOTS
            prior = (graph.closure(old_terms[acc]) | known) - ROOTS
            for a in Aspect:
                new_terms = [x for x in evidence if graph.aspect(x[0]) == a and x[0] not in prior]
                truth = graph.closure(x[0] for x in new_terms) - ROOTS - prior
                if not truth:
                    continue
                if (row, a) in seen:
                    raise ValueError(f"Repeated sequence and aspect {acc} {a} {name}")
                seen.add((row, a))
                if acc in excluded:
                    audit["prior_queries"] += 1
                    continue
                cases.append(
                    dict(
                        accession=acc,
                        row=row,
                        species=name,
                        aspect=a,
                        truth=sorted(truth),
                        mask=sorted(t for t in prior if graph.aspect(t) == a),
                        category=category(graph, prior, a),
                        visible=category(graph, known, a),
                        evidence=sorted(set(new_terms)),
                    )
                )
        print(name, len(cases) - start, flush=True)
    return cases, dict(audit)


def main():
    if sha256_file(REFERENCE / "manifest.json") != META["manifest_sha256"]:
        raise ValueError("Wrong reference")
    sources = {
        file: sha256_file(ROOT / "gaf" / file)
        for file in ["pom.tsv", *[f for _, a, b, _, _ in panels() for f in (a, b)]]
    }
    lock = DEST / "sources.json"
    if lock.exists() and json.loads(lock.read_text())["files"] != sources:
        raise ValueError("Annotation files changed")
    snapshot = Snapshot(REFERENCE, verify=True)
    with duckdb.connect(str(REFERENCE / "biology.duckdb"), read_only=True) as con:
        cases, audit = build(snapshot, con)
        targets = sorted({c["accession"] for c in cases})
        annotated = np.flatnonzero(snapshot.labels.direct.getnnz(axis=1))
        for file, key, values in [
            ("targets", "canonical_accession", targets),
            ("reference", "vector_row", annotated.tolist()),
        ]:
            query = (
                "select canonical_accession, sequence from proteins where "  # noqa: S608
                + key
                + " in (select unnest(?)) order by 1"
            )
            with (ROOT / f"{file}.fa").open("w", newline="\n") as f:
                for name, seq in con.execute(query, [values]).fetchall():
                    f.write(f">{name}\n{seq}\n")
    snapshot.close()
    encoded = json.dumps(cases, sort_keys=True, ensure_ascii=True).encode()
    (ROOT / "cases.json").write_bytes(encoded)
    info = dict(
        files=sources,
        excluded_sha256=sha256_file(DEST / "excluded.txt"),
        audit=audit,
        cases_sha256=sha256_file(ROOT / "cases.json"),
        bundle_sha256=sha256_file(BUNDLE),
        proteins=len(targets),
        queries=len(cases),
    )
    if lock.exists() and json.loads(lock.read_text()) != info:
        raise ValueError("Cohort changed")
    if not lock.exists():
        lock.write_text(json.dumps(info, indent=2) + "\n", newline="\n")
    print(len(targets), len(cases), Counter(c["category"] for c in cases), audit)


if __name__ == "__main__":
    main()
