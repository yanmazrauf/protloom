"""Run one method per process on the same ordered protein list."""

import argparse
import json
import shutil
import subprocess
import time
from collections import defaultdict

import duckdb
import numpy as np

from benchmarks.cohort import BUNDLE, DEST, REFERENCE, ROOT
from protloom.config import MethodConfig
from protloom.data.snapshots import Snapshot, sha256_file
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import Engine, EngineQuery
from protloom.mlp import Reranker, propagation_edges
from protloom.ontology import ROOTS, Aspect, OntologyError

METHODS = ("protloom", "transfer", "mlp", "diamond", "proteinfer")


def align(snapshot):
    binary = shutil.which("diamond") or str(ROOT / "diamond.exe")
    db = str(ROOT / "pool")
    tool = [binary, "makedb", "--in", str(ROOT / "reference.fa"), "--db", db]
    subprocess.run([*tool, "--threads", "3", "--quiet"], check=True)  # noqa: S603
    query = [
        binary,
        "blastp",
        "-q",
        str(ROOT / "targets.fa"),
        "-d",
        db,
        "--sensitive",
        "--max-target-seqs",
        "0",
        "--evalue",
        "0.001",
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "bitscore",
        "--threads",
        "3",
        "--quiet",
    ]
    start = time.perf_counter()
    output = subprocess.check_output(query, text=True)  # noqa: S603
    hits = defaultdict(dict)
    for line in output.splitlines():
        q, s, bits = line.split()
        if q != s:
            hits[q][s] = max(hits[q].get(s, 0), float(bits))
    subjects = sorted({s for h in hits.values() for s in h})
    with duckdb.connect(str(snapshot.path / "biology.duckdb"), read_only=True) as con:
        rows = dict(
            con.execute(
                "SELECT canonical_accession, vector_row FROM proteins "
                "WHERE canonical_accession IN (SELECT unnest(?))",
                [subjects],
            ).fetchall()
        )
    return hits, rows, time.perf_counter() - start


def diamond_scores(snapshot, hits, rows, aspects):
    # The cohort excludes queries with any other identical sequence.
    idx = np.array([rows[s] for s in hits], dtype=int)
    bits = np.array(list(hits.values()))
    result = {}
    for a in aspects:
        keep = snapshot.aspect_annotated[a][idx]
        if not keep.any():
            result[a] = {}
            continue
        weights = bits[keep] / bits[keep].sum()
        vote = snapshot.labels.propagated[idx[keep]].T @ weights
        result[a] = {
            snapshot.term_ids[i]: float(vote[i])
            for i in np.flatnonzero(vote)
            if snapshot.term_aspect[i] == a and snapshot.term_ids[i] not in ROOTS
        }
    return result


def project(graph, vocab):
    columns = {}
    source = []
    target = []
    for i, t in enumerate(vocab):
        try:
            term = graph.canonical(t)
        except OntologyError:
            continue
        if term not in ROOTS:
            source.append(i)
            target.append(columns.setdefault(term, len(columns)))
    for t in sorted(graph.closure(columns) - ROOTS):
        columns.setdefault(t, len(columns))
    child, parent = propagation_edges(graph, columns)

    def score(x, aspects):
        v = np.zeros(len(columns))
        np.maximum.at(v, target, x[source])
        np.maximum.at(v, parent, v[child])
        result = {a: {} for a in aspects}
        for t, i in columns.items():
            a = graph.aspect(t)
            if a in result and v[i] > 0:
                result[a][t] = float(v[i])
        return result

    return score


def main(method):
    info = json.loads((DEST / "sources.json").read_text())
    if sha256_file(ROOT / "cases.json") != info["cases_sha256"]:
        raise ValueError("Wrong cohort")
    cases = json.loads((ROOT / "cases.json").read_text())
    by_id = defaultdict(list)
    for c in cases:
        by_id[c["accession"]].append(c)
    snapshot = Snapshot(REFERENCE)
    reranker = Reranker(snapshot, ROOT / "models")
    if reranker.digest != sha256_file(BUNDLE) or reranker.digest != info["bundle_sha256"]:
        raise ValueError("Wrong model bundle")
    engine = Engine(snapshot, MethodConfig(), reranker=reranker if method == "protloom" else None)
    overhead = 0.0
    if method == "diamond":
        hits, hit_rows, overhead = align(snapshot)
    if method == "proteinfer":
        with np.load(ROOT / "proteinfer.npz") as data:
            network = dict(data)
        forward = project(snapshot.ontology, network.pop("terms"))
        if list(network) != sorted(by_id):
            raise ValueError("Sequence order changed")
        overhead = sum(json.loads((ROOT / "proteinfer-time.json").read_text()))
    elapsed = []
    output = {}
    heads = {}
    for i, acc in enumerate(sorted(by_id)):
        group = by_id[acc]
        aspects = [Aspect(c["aspect"]) for c in group]
        row = group[0]["row"]
        if method in {"protloom", "transfer", "mlp"}:
            record = snapshot.store.proteins_by_rows([row])[row]
            assert record.accession == acc
            vector = snapshot.vectors.vectors(np.array([row]))[0]
            known = set(snapshot.term_ids[snapshot.labels.direct[row].indices])
            negative = set(snapshot.term_ids[snapshot.labels.negated[row].indices]) - known
            query = EngineQuery(
                vector,
                snapshot.store.sequence(record.protein_id),
                aspects,
                [KnownTerm(t, 1.0) for t in sorted(known)],
                frozenset(negative),
                acc,
                taxon_id=record.organism_id,
                limit=None,
            )
        start = time.perf_counter()
        if method == "diamond":
            scores = diamond_scores(snapshot, hits[acc], hit_rows, aspects)
        elif method == "proteinfer":
            scores = forward(network[acc], aspects)
        elif method == "mlp":
            scores = {a: reranker.score(a, vector, np.array([row])).propagated for a in aspects}
        else:
            result = engine.predict(query)
            scores = {g.aspect: {p.go_id: p.score for p in g.predictions} for g in result.aspects}
            if method == "protloom":
                heads[acc] = {g.aspect: g.mlp_head for g in result.aspects}
        elapsed.append(time.perf_counter() - start)
        for c in group:
            a = c["aspect"]
            output[acc + a] = scores[a]
        if i % 50 == 0:
            print(method, i, round(sum(elapsed) + overhead, 2), flush=True)
    seconds = sum(elapsed) + overhead
    print(method, len(elapsed), round(seconds, 3), flush=True)
    snapshot.close()
    with (ROOT / f"{method}.json").open("w") as f:
        json.dump(dict(scores=output, seconds=seconds, heads=heads, cohort=info["cases_sha256"]), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    main(parser.parse_args().method)
