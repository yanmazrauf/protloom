"""Take new CAFA5 targets from species absent from supervised training."""

import json
import tarfile
from collections import Counter, defaultdict

import numpy as np

from benchmarks.ablation import cohort
from benchmarks.fusion.train import ROOT, SNAPSHOT
from benchmarks.transfer.train import design
from benchmarks.validation import cohort as validation
from protloom.data.preparation import H5Embeddings, iter_fasta
from protloom.data.snapshots import Snapshot
from protloom.data.vectors import normalize_vectors
from protloom.engine.knowledge import visible_from_terms
from protloom.ontology import ROOTS
from protloom.schemas import sequence_sha256
from research.cafa5 import SOURCE

SPECIES = {
    3702: "arabidopsis",
    284812: "fission_yeast",
    6239: "worm",
    7227: "fly",
    7955: "zebrafish",
    44689: "dicty",
}


def screen(seqs, pool, history):
    db = {p: seqs[p] for p in sorted(pool)}
    for i, source in enumerate([validation.HISTORY, SOURCE]):
        for r in iter_fasta(source / "proteins.fasta.gz"):
            if r.accession in history:
                db[f"prior{i}_{r.accession}"] = r.sequence
    if {p.split("_", 1)[1] for p in db if p.startswith("prior")} != history:
        raise ValueError("Incomplete prior screen")
    validation.screen({"seq": db, "eligible": sorted(pool)}, root=ROOT)
    blocked = set()
    seen = {db[p] for p in db.keys() - pool.keys()}
    links = defaultdict(set)
    for line in (ROOT / "hits.tsv").read_text().splitlines():
        p, q, *_ = line.split()
        if q not in pool:
            blocked.add(p)
        elif p != q:
            links[p].add(q)
            links[q].add(p)
    for p in sorted(pool, key=cohort.key):
        if p not in blocked and seqs[p] not in seen:
            yield p
            seen.add(seqs[p])
            blocked.update(links[p])


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        _, used, _, _ = design(snap)
        history = cohort.previous_targets() | set(used)
        hashes = set(snap.row_sequence_hash)
        graph = snap.ontology
        seqs = {}
        taxa = {}
        for r in iter_fasta(SOURCE / "proteins.fasta.gz"):
            if (
                r.taxon_id in SPECIES
                and r.reviewed
                and r.accession not in history
                and len(r.sequence) <= 4000
                and sequence_sha256(r.sequence) not in hashes
            ):
                seqs[r.accession] = r.sequence
                taxa[r.accession] = SPECIES[r.taxon_id]
        toi = set((cohort.CAFA / "toi_2025_03.tsv").read_text().split()) - ROOTS
        pool = defaultdict(list)
        with tarfile.open(cohort.ARCHIVE) as archive:
            known = cohort.read_labels(archive, "known_t0", seqs)
            for category, name in cohort.CATEGORIES.items():
                truth = cohort.read_labels(archive, f"eval_terms_{name}_2025_03", seqs)
                for p, terms in truth.items():
                    visible = visible_from_terms(graph, known.get(p, ()))
                    new = (graph.closure(terms) - visible.terms()) & toi
                    for a in sorted({graph.aspect(t) for t in new}):
                        if visible.category(a).value == category:
                            pool[p].append(
                                dict(
                                    accession=p,
                                    organism=taxa[p],
                                    category=category,
                                    aspect=a.value,
                                    known=sorted(known.get(p, ())),
                                    truth=sorted(t for t in new if graph.aspect(t) == a),
                                )
                            )
        print(len(pool), len(history), flush=True)
        selected = list(screen(seqs, pool, history))
        embeddings = H5Embeddings(SOURCE / "per-protein.h5").load(selected)
        ids = [p for p in selected if p in embeddings]
        cases = [c for p in ids for c in pool[p]]
        x = normalize_vectors(np.stack([embeddings[p] for p in ids]))
        np.savez(ROOT / "vectors.npz", ids=ids, x=x)
        (ROOT / "cases.json").write_text(json.dumps(cases, sort_keys=True))
        print(
            len(selected),
            len(ids),
            len(cases),
            Counter((c["category"], c["aspect"]) for c in cases),
        )
    finally:
        snap.close()


if __name__ == "__main__":
    main()
