"""Score the production rule and its matched retrieval controls."""

import json

import numpy as np

from benchmarks.transfer.train import ROOT, SNAPSHOT, design
from protloom.config import TRANSFER_TEMPERATURE, MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.data.vectors import Neighbors, build_index
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.engine.ranking import rank_predictions
from protloom.ontology import Aspect


def mean(left, right):
    n = int(bool(left)) + int(bool(right))
    return {t: round((left.get(t, 0) + right.get(t, 0)) / n, 6) for t in left.keys() | right.keys()}


def main():
    snap = Snapshot(SNAPSHOT, verify=True)
    try:
        cases, ids, rows, exclude = design(snap)
        blocked = np.flatnonzero(exclude)
        engine = Engine(snap, MethodConfig())
        output = ROOT / "predictions"
        output.mkdir(exist_ok=True)
        meta = dict(
            method=engine.method.transfer_fingerprint(),
            snapshot=sha256_file(SNAPSHOT / "manifest.json"),
            cases=sha256_file(ROOT / "cases.json"),
            excluded=len(blocked),
            reference=len(exclude) - len(blocked),
        )
        signature = output / "inputs.json"
        if signature.exists() and json.loads(signature.read_text()) != meta:
            raise ValueError("Stale predictions")
        signature.write_text(json.dumps(meta))
        by_id = dict(zip(ids, rows, strict=True))
        for a in Aspect:
            eligible = np.flatnonzero(snap.aspect_annotated[a] & ~exclude)
            index = build_index(snap.vectors.vectors(eligible))
            for c in cases:
                if c["aspect"] != a.value:
                    continue
                p = c["accession"]
                path = output / f"{p}-{a.value}.json"
                if path.exists():
                    continue
                rec = snap.store.protein_by_identifier(p)
                vector = snap.vectors.vectors(np.array([by_id[p]]))
                query = EngineQuery(
                    vector=vector[0],
                    sequence=snap.store.sequence(rec.protein_id),
                    accession=p,
                    aspects=[a],
                    taxon_id=rec.organism_id,
                    limit=None,
                    exclude_rows=blocked,
                    known=[KnownTerm(t, 1.0) for t in c["known"]],
                )
                state = engine.request_state(query)
                if state.knowledge.category(a).value != c["category"] or not np.array_equal(
                    state.excluded, blocked
                ):
                    raise ValueError("Inconsistent query")
                production = {r.go_id: r.score for r in rank_predictions(state, a, None)}
                seq = state.sequence_vote(a, state.query_neighbors, TRANSFER_TEMPERATURE)
                ann, _ = state.annotation_vote(a)
                sims, idx = index.search(vector, engine.method.candidates.neighbors)
                simple = state.sequence_vote(
                    a, Neighbors(eligible[idx], sims), TRANSFER_TEMPERATURE
                )
                scores = dict(
                    previous=mean(seq, ann),
                    sequence=mean(seq, {}),
                    eligible=mean(simple, {}),
                    protloom=production,
                )
                if c["category"] == "PK":
                    for values in scores.values():
                        for t in state.knowledge.closure[a]:
                            values.pop(t, None)
                    if scores["previous"] != production:
                        raise ValueError("Same-aspect rule changed")
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(scores, allow_nan=False))
                temp.replace(path)
            print(a, flush=True)
    finally:
        snap.close()


if __name__ == "__main__":
    main()
