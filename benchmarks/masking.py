"""Recover one hidden experimental leaf on proteins outside the dated panels."""

import argparse
import hashlib
import json
from collections import Counter

import duckdb
import numpy as np

from benchmarks.cohort import BUNDLE, DEST, META, REFERENCE, ROOT
from benchmarks.metrics import resample_weights
from benchmarks.report import ranking, write
from benchmarks.similarity import search, strata
from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.mlp import Reranker
from protloom.ontology import ROOTS


def digest(value):
    return hashlib.sha256(value.encode()).digest()


def prepare(snapshot):
    blocked = set((DEST / "excluded.txt").read_text().split())
    blocked.update(c["accession"] for c in json.loads((ROOT / "cases.json").read_text()))
    with duckdb.connect(str(REFERENCE / "biology.duckdb"), read_only=True) as db:
        rows = db.execute("""
            SELECT canonical_accession, vector_row FROM proteins
            WHERE vector_row IS NOT NULL
            QUALIFY count(*) OVER (PARTITION BY sequence_sha256) = 1
        """).fetchall()
    direct = snapshot.labels.direct
    eligible = np.diff(direct.indptr) >= 2
    pool = [(acc, row) for acc, row in rows if eligible[row] and acc not in blocked]
    candidates = {}
    graph = snapshot.ontology
    for acc, row in sorted(pool, key=lambda pair: digest(pair[0])):
        leaves = graph.leaves(snapshot.term_ids[direct[row].indices]) - ROOTS
        counts = Counter(graph.aspect(t) for t in leaves)
        choices = [t for t in leaves if counts[graph.aspect(t)] >= 2]
        if choices:
            target = min(choices, key=lambda t: digest(acc + t))
            candidates[acc] = (row, str(target))
        if len(candidates) == 6144:
            break
    # The first 2,048 eligible accessions were screened during development.
    candidates = dict(list(candidates.items())[2048:])
    fasta = ROOT / "masked.fa"
    lines = (ROOT / "reference.fa").read_text().splitlines()
    with fasta.open("w") as handle:
        for header, sequence in zip(lines[::2], lines[1::2], strict=True):
            if header[1:] in candidates:
                handle.write(f"{header}\n{sequence}\n")
    search(fasta, ROOT / "masked.tsv")
    with (ROOT / "masked.tsv").open() as handle:
        matches = strata(candidates, handle)
    print(Counter(label for label, _ in matches.values()))
    selected = {}
    for group in ("remote", "close"):
        ids = [a for a in candidates if matches[a][0] == group][:192]
        for acc in ids:
            selected[acc] = (*candidates[acc], *matches[acc])
    (ROOT / "masked.json").write_text(json.dumps(selected))


def evaluate(snapshot, method):
    model = Reranker(snapshot, ROOT / "models")
    if model.digest != sha256_file(BUNDLE):
        raise ValueError("Unexpected model bundle")
    engine = Engine(snapshot, MethodConfig(), reranker=model)
    cases = json.loads((ROOT / "masked.json").read_text())
    output = []
    for acc, (row, target, group, identity) in cases.items():
        graph = snapshot.ontology
        aspect = graph.aspect(target)
        known = set(snapshot.term_ids[snapshot.labels.direct[row].indices])
        known.remove(target)
        mask = graph.closure(known) - ROOTS
        if target in mask or not any(graph.aspect(t) == aspect for t in mask):
            raise ValueError("Invalid partial knowledge mask")
        truth = graph.closure([target]) - ROOTS - mask
        negative = set(snapshot.term_ids[snapshot.labels.negated[row].indices]) - known
        record = snapshot.store.proteins_by_rows([row])[row]
        if record.accession != acc:
            raise ValueError("Wrong sequence")
        query = EngineQuery(
            snapshot.vectors.vectors(np.array([row]))[0],
            snapshot.store.sequence(record.protein_id),
            [aspect],
            [KnownTerm(t, 1.0) for t in sorted(known)],
            frozenset(negative),
            acc,
            taxon_id=record.organism_id,
            limit=None,
        )
        result = engine.predict(query).aspects[0]
        if result.mlp_head is not None:
            raise ValueError("Wrong routing for held-out sequence")
        scores = {p.go_id: p.score for p in result.predictions}
        ap, recall, *_ = ranking(scores, truth, mask)
        output.append(
            dict(
                accession=acc,
                aspect=aspect,
                hidden=target,
                similarity=group,
                identity=identity,
                targets="|".join(sorted(truth)),
                **{method + "_ap": round(ap, 7), method + "_r20": round(recall, 7)},
            )
        )
    if method == "previous":
        (ROOT / "masked-previous.json").write_text(json.dumps(output))
    else:
        previous = json.loads((ROOT / "masked-previous.json").read_text())
        for record_out, old in zip(output, previous, strict=True):
            if any(v != record_out[k] for k, v in old.items() if k in record_out):
                raise ValueError("Mismatched masked panels")
            record_out.update(old)
        write("masked.csv", output)
        summarize(output)


def summarize(output):
    """Report paired changes separately by identity, one query per protein."""
    for group in ("remote", "close"):
        rows = [r for r in output if r["similarity"] == group]
        weights = resample_weights([r["accession"] for r in rows])
        for metric in ("ap", "r20"):
            new = np.array([float(r["protloom_" + metric]) for r in rows])
            old = np.array([float(r["previous_" + metric]) for r in rows])
            delta = weights @ (new - old) / len(rows)
            interval = np.quantile(delta, [0.0125, 0.9875])
            print(group, len(rows), metric, old.mean(), new.mean(), (new - old).mean(), interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "previous", "protloom"])
    stage = parser.parse_args().stage
    if sha256_file(REFERENCE / "manifest.json") != META["manifest_sha256"]:
        raise ValueError("Unexpected reference")
    snap = Snapshot(REFERENCE)
    if stage == "prepare":
        prepare(snap)
    else:
        evaluate(snap, stage)
    snap.close()
