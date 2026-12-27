"""Score the frozen CAFA5 test queries against one target-free reference."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.ablation import cohort
from benchmarks.validation.cohort import fasta
from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.data.vectors import build_index
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.ontology import Aspect

ROOT = Path("data/comparison")
DEST = Path(__file__).parent
SNAPSHOT = cohort.SNAPSHOT


def test_cases():
    path = cohort.ROOT / "cases.json"
    study = json.loads((cohort.DEST / "manifest.json").read_text())
    if (
        sha256_file(path) != study["sha256"][path.as_posix()]
        or MethodConfig().transfer_fingerprint() != study["transfer"]
    ):
        raise ValueError("Test cases or production method changed")
    return [c for c in json.loads(path.read_text()) if c["split"] == "test"]


def prepare(snapshot, cases):
    ids = sorted({c["accession"] for c in cases})
    targets = {p: snapshot.store.protein_by_identifier(p) for p in ids}
    sequences = {p: snapshot.store.sequence(r.protein_id) for p, r in targets.items()}
    held = {r.sequence_sha256 for r in targets.values()}
    exclude = np.isin(snapshot.row_sequence_hash, list(held))
    rows = np.array([r.vector_row for r in targets.values()])
    if not exclude[rows].all() or len(held) != len(ids):
        raise ValueError("Test identity mismatch")
    pending = ROOT / "targets.tmp"
    fasta(pending, ids, sequences)
    counts = dict(total=len(exclude), excluded=int(exclude.sum()), train=int((~exclude).sum()))
    print(counts, Counter(c["category"] for c in cases), flush=True)
    provenance = dict(
        cases=sha256_file(cohort.ROOT / "cases.json"),
        snapshot=sha256_file(SNAPSHOT / "manifest.json"),
        targets=sha256_file(pending),
        **counts,
    )
    path = ROOT / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != provenance:
        raise ValueError("Use an empty comparison directory")
    pending.replace(ROOT / "targets.fa")
    path.write_text(json.dumps(provenance, indent=2))
    return targets, sequences, rows, exclude


def mlp(snap, ids, query_rows, exclude, seed, root=ROOT):
    from benchmarks.validation.mlp import fit

    queries = snap.vectors.vectors(query_rows)
    outputs = []
    terms = []
    counts = {}
    for aspect in Aspect:
        rows = np.flatnonzero(snap.aspect_annotated[aspect] & ~exclude)
        labels = snap.labels.propagated[rows]
        cols = np.flatnonzero(
            (snap.term_aspect == aspect) & (np.asarray(labels.sum(axis=0)).ravel() > 0)
        )
        counts[aspect.value] = [len(rows), len(cols)]
        print(aspect, counts[aspect.value], flush=True)
        outputs.append(fit(snap.vectors.vectors(rows), labels[:, cols], queries, seed=seed))
        terms.extend(snap.term_ids[cols])
    name = f"mlp{seed}" if seed else "mlp"
    np.savez(root / f"{name}.npz", terms=terms, **dict(zip(ids, np.hstack(outputs), strict=True)))
    (root / "training.json").write_text(json.dumps(counts))


def transfer(snap, cases, targets, sequences, exclude):
    engine = Engine(snap, MethodConfig())
    blocked = np.flatnonzero(exclude)
    annotated = np.logical_or.reduce(list(snap.aspect_annotated.values()))
    rows = np.flatnonzero(annotated & ~exclude)
    index = build_index(snap.vectors.vectors(rows))
    folder = ROOT / "local"
    folder.mkdir(exist_ok=True)
    for i, c in enumerate(cases):
        p = c["accession"]
        a = Aspect(c["aspect"])
        record = targets[p]
        path = folder / f"{p}-{a.value}.json"
        if path.exists():
            continue
        vector = snap.vectors.vectors(np.array([record.vector_row]))
        q = EngineQuery(
            vector=vector[0],
            sequence=sequences[p],
            accession=p,
            taxon_id=record.organism_id,
            aspects=[a],
            limit=None,
            known=[KnownTerm(t, 1.0) for t in c["known"]],
            exclude_rows=blocked,
        )
        result = engine.predict(q).aspects[0]
        state = engine.request_state(q)
        if state.knowledge.category(a).value != c["category"] or not np.array_equal(
            state.excluded, blocked
        ):
            raise ValueError("Mismatched query")
        sim, near = index.search(vector, 1)
        digest = snap.row_sequence_hash[rows[near[0, 0]]]
        columns = set()
        for row in snap.rows_with_sequence(digest):
            if not exclude[row]:
                columns.update(snap.labels.propagated[row].indices)
        best = {
            str(snap.term_ids[col]): float(np.clip(sim[0, 0], 0, 1))
            for col in columns
            if snap.term_aspect[col] == a
        }
        scores = dict(
            protloom={r.go_id: r.score for r in result.predictions},
            sequence={r.go_id: r.neighbor_score or 0.0 for r in result.predictions},
            knn=state.neighbor_scores(a, 10),
            nearest=best,
        )
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(scores, allow_nan=False))
        temp.replace(path)
        if i % 100 == 0:
            print(i, c["category"], a, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["mlp", "transfer", "seeds"])
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    cases = test_cases()
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        targets, sequences, rows, exclude = prepare(snap, cases)
        if args.method == "transfer":
            transfer(snap, cases, targets, sequences, exclude)
        else:
            for seed in [0] if args.method == "mlp" else [1, 2]:
                mlp(snap, list(targets), rows, exclude, seed)
    finally:
        snap.close()


if __name__ == "__main__":
    main()
