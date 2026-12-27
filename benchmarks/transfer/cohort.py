"""Reserve previously unused CAFA5 queries with no knowledge in the target aspect."""

import json
import tarfile
from collections import defaultdict
from pathlib import Path

import duckdb

from benchmarks.ablation import cohort
from benchmarks.validation import cohort as validation
from protloom.data.preparation import iter_fasta
from protloom.data.snapshots import sha256_file
from protloom.engine.knowledge import visible_from_terms
from protloom.ontology import ROOTS, Ontology

ROOT = Path("data/transfer")
DEST = Path(__file__).parent


def previous():
    path = cohort.ROOT / "cases.json"
    manifest = json.loads((cohort.DEST / "manifest.json").read_text())
    if sha256_file(path) != manifest["sha256"][path.as_posix()]:
        raise ValueError("Unexpected prior split")
    return json.loads(path.read_text())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    used = {c["accession"] for c in previous()}
    history = cohort.previous_targets()
    with duckdb.connect(str(cohort.SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        rows = db.execute(
            "SELECT canonical_accession, organism_id, sequence FROM proteins "
            "WHERE vector_row IS NOT NULL AND length <= 4000"
        ).fetchall()
    seq = {p: s for p, _, s in rows}
    taxa = {p: t for p, t, _ in rows}
    eligible = seq.keys() - used - history
    graph = Ontology.from_obo(cohort.SNAPSHOT / "go-basic.obo")
    toi = set((cohort.CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
    pool = defaultdict(list)
    with tarfile.open(cohort.ARCHIVE) as archive:
        known = cohort.read_labels(archive, "known_t0", eligible)
        for category in ("NK", "LK"):
            name = cohort.CATEGORIES[category]
            truth = cohort.read_labels(archive, f"eval_terms_{name}_2025_03", eligible)
            for p, terms in truth.items():
                visible = visible_from_terms(graph, known.get(p, ()))
                new = (graph.closure(terms) - visible.terms()) & toi
                for a in sorted({graph.aspect(t) for t in new}):
                    if visible.category(a).value == category:
                        pool[p].append(
                            dict(
                                accession=p,
                                organism=cohort.TAXA[taxa[p]],
                                category=category,
                                aspect=a.value,
                                split="reserve",
                                known=sorted(known.get(p, ())),
                                truth=sorted(t for t in new if graph.aspect(t) == a),
                            )
                        )
    dbseq = {p: seq[p] for p in sorted(used | pool.keys())}
    for i, source in enumerate([validation.HISTORY, validation.SWISS]):
        for record in iter_fasta(source / "proteins.fasta.gz"):
            if record.accession in history:
                dbseq[f"prior{i}_{record.accession}"] = record.sequence
    if {p.split("_", 1)[1] for p in dbseq if p.startswith("prior")} != history:
        raise ValueError("Incomplete historical screen")
    validation.screen({"seq": dbseq, "eligible": sorted(pool)}, root=ROOT)
    blocked = set()
    seen = {dbseq[p] for p in dbseq.keys() - pool.keys()}
    links = defaultdict(set)
    for line in (ROOT / "hits.tsv").read_text().splitlines():
        p, q, *_ = line.split()
        if q not in pool:
            blocked.add(p)
        elif p != q:
            links[p].add(q)
            links[q].add(p)
    cases = []
    for p in sorted(pool, key=cohort.key):
        if p not in blocked and seq[p] not in seen:
            cases.extend(pool[p])
            seen.add(seq[p])
            blocked.update(links[p])
    (ROOT / "cases.json").write_text(json.dumps(cases, sort_keys=True))
    print(len(pool), len({c["accession"] for c in cases}), len(cases))


if __name__ == "__main__":
    main()
