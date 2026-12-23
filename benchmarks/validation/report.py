"""Compare complete rankings with identical ontology and known-term exclusions."""

import csv
import json
from collections import Counter, defaultdict

import duckdb
import numpy as np

from benchmarks.metrics import DRAWS, average_precision, curves, fmax, interval, resample_weights
from benchmarks.validation.cohort import (
    DEST,
    HISTORY,
    OUT,
    ROOT,
    SNAPSHOT,
    SWISS,
    TAXA,
    families,
    settings,
    split_families,
)
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError

METHODS = ("protloom", "knn", "mlp", "proteinfer")


def family_groups(ids, pfam):
    """Resample linked targets together, including transitive domain overlap."""
    parent = {p: p for p in ids}

    def find(p):
        while parent[p] != p:
            p = parent[p]
        return p

    first = {}
    for p in ids:
        for f in pfam[p]:
            parent[find(p)] = find(first.setdefault(f, p))
    return [find(p) for p in ids]


def verify(pool, data):
    targets = set(data["targets"])
    train = set(data["reference"])
    prev = set(pool["previous"])
    with duckdb.connect(str(SNAPSHOT / "biology.duckdb"), read_only=True) as db:
        ids = {
            p
            for (p,) in db.execute(
                "select canonical_accession from proteins where vector_row is not null"
            ).fetchall()
        }
        end = db.execute("select max(annotation_date) from annotations").fetchone()[0]
    if ids != train or end > "20260728" or targets & (train | prev):
        raise ValueError("Historical reference mismatch")
    seq = {pool["seq"][p] for p in targets}
    if len(seq) != len(targets) or any(pool["seq"][q] in seq for q in train | prev):
        raise ValueError("Sequence overlap")
    blocked = train | prev | targets
    with (ROOT / "hits.tsv").open() as rows:
        for line in rows:
            p, q, *_ = line.split()
            if p in targets and p != q and q in blocked:
                raise ValueError("Alignment overlap")
    assigned = families(pool)
    split = split_families(pool, data["targets"], train, assigned)
    if (
        set(split["reference"]) != train
        or split["pfam"] != data["pfam"]
        or split["novel"] != data["novel"]
    ):
        raise ValueError("Family overlap or assignment mismatch")
    hashes = json.loads((OUT / "inputs.json").read_text())
    for p in [
        ROOT / "pool.json",
        ROOT / "holdout.json",
        ROOT / "query.npz",
        SNAPSHOT / "manifest.json",
    ]:
        if hashes[p.name] != sha256_file(p):
            raise ValueError("Inference input changed")
    if hashes["method"] != settings().fingerprint():
        raise ValueError("Method changed")


def neural(path, ids, graph, columns):
    with np.load(path) as f:
        src, dst = [], []
        for j, t in enumerate(f["terms"]):
            try:
                term = graph.canonical(str(t))
            except OntologyError:
                continue
            if term in columns:
                src.append(j)
                dst.append(columns[term])
        matrix = np.zeros((len(ids), len(columns)), dtype=np.float32)
        for row, p in enumerate(ids):
            np.maximum.at(matrix[row], dst, f[p][src])
        return matrix


def matrices(pool, data, aspect, ids, graph):
    terms = sorted(
        t
        for t in graph.terms
        if not graph.terms[t].obsolete and graph.aspect(t) == aspect and t not in ROOTS
    )
    cols = {t: j for j, t in enumerate(terms)}
    truth = np.zeros((len(ids), len(terms)), dtype=bool)
    scores = {m: np.zeros_like(truth, dtype=np.float32) for m in METHODS[:2]}
    for m in METHODS[2:]:
        scores[m] = neural(ROOT / f"{m}.npz", ids, graph, cols)
    for i, p in enumerate(ids):
        t = data["targets"][p][aspect.value]
        truth[i, [cols[g] for g in t]] = True
        row = json.loads((OUT / f"{p}-{aspect.value}.json").read_text())
        for m in METHODS[:2]:
            for term, v in row[m].items():
                if term in cols:
                    scores[m][i, cols[term]] = v
    for term in sorted(terms, key=lambda t: len(graph.ancestors(t)), reverse=True):
        for parent in graph.parents(term):
            if parent in cols:
                for mat in scores.values():
                    np.maximum(mat[:, cols[parent]], mat[:, cols[term]], out=mat[:, cols[parent]])
    for i, p in enumerate(ids):
        known = [cols[t] for t in graph.closure(pool["known"][p]) if t in cols]
        if truth[i, known].any():
            raise ValueError("Known label in ground truth")
        for mat in scores.values():
            mat[i, known] = 0
    return truth, scores


def summarize(matrix, truth, weights):
    if not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1:
        raise ValueError("Invalid score")
    values = curves(matrix, truth)
    ap = np.array([average_precision(x, y) for x, y in zip(matrix, truth, strict=True)])
    point = fmax(values, np.ones((1, len(ap))))[0]
    boot = np.concatenate([fmax(values, w) for w in np.split(weights, 20)])
    return ap, (point, ap.mean()), (boot, weights @ ap / weights.sum(1)), values[2, :, 0].mean()


def write_table(name, header, rows):
    with (DEST / name).open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(header.split())
        for row in rows:
            out.writerow(
                [round(float(x), 6) if isinstance(x, (np.floating, float)) else x for x in row]
            )


def main():
    pool = json.loads((ROOT / "pool.json").read_text())
    data = json.loads((ROOT / "holdout.json").read_text())
    verify(pool, data)
    graph = Ontology.from_obo(SNAPSHOT / "go-basic.obo")
    taxa = {t: n for n, t in TAXA.items()}
    results, paired, individual = [], [], []
    outcomes = Counter()
    for a in Aspect:
        ids = sorted(p for p, labels in data["targets"].items() if a.value in labels)
        truth, scores = matrices(pool, data, a, ids, graph)
        ap_by_id = defaultdict(list)
        for cohort in ("all", "novel"):
            mask = np.array([cohort == "all" or p in data["novel"] for p in ids])
            groups = family_groups(np.asarray(ids)[mask], data["pfam"])
            draws = resample_weights(groups)
            for m, mat in scores.items():
                ap, point, boot, coverage = summarize(mat[mask], truth[mask], draws)
                results.append(
                    [
                        cohort,
                        a.value,
                        m,
                        len(groups),
                        len(set(groups)),
                        truth[mask].sum(),
                        *point,
                        coverage,
                    ]
                )
                if m == "protloom":
                    base, baseline_draws = point, boot
                else:
                    for j, metric in enumerate(["Fmax", "MAP"]):
                        diff = baseline_draws[j] - boot[j]
                        adjusted = ["", ""]
                        if cohort == "all" and j == 0 and m == "knn":
                            tail = 0.05 / 6
                            adjusted = np.quantile(diff, [tail, 1 - tail])
                        paired.append(
                            [
                                cohort,
                                a.value,
                                m,
                                metric,
                                base[j] - point[j],
                                *interval(diff),
                                *adjusted,
                            ]
                        )
                if cohort == "all":
                    for p, value in zip(ids, ap, strict=True):
                        ap_by_id[p].append(value)
            if cohort == "all":
                for i, p in enumerate(ids):
                    status = json.loads((OUT / f"{p}-{a.value}.json").read_text())["outcome"]
                    outcomes[status] += 1
                    individual.append(
                        [
                            p,
                            taxa[pool["taxon"][p]],
                            a.value,
                            int(p in data["novel"]),
                            groups[i],
                            truth[i].sum(),
                            status,
                            *ap_by_id[p],
                        ]
                    )
        print(a.value, len(ids), flush=True)
    write_table(
        "scores.csv", "sample aspect method n clusters positives fmax map coverage", results
    )
    write_table(
        "contrasts.csv",
        "sample aspect comparator metric difference low high adjusted_low adjusted_high",
        paired,
    )
    write_table(
        "targets.csv",
        "accession organism aspect novel cluster positives outcome " + " ".join(METHODS),
        individual,
    )
    paths = [
        *sorted(HISTORY.glob("*.gz")),
        SWISS / "go-basic.obo",
        SWISS / "per-protein.h5",
        SWISS / "proteins.fasta.gz",
        ROOT / "proteinfer.tar.gz",
        ROOT / "proteinfer.npz",
        ROOT / "mlp.npz",
        ROOT / "encoded.txt",
        ROOT / "query.npz",
        *sorted(SWISS.glob("go-*tax*.obo")),
        SWISS / "nodes.dmp",
        SWISS / "merged.dmp",
        ROOT / "targets.fa",
        ROOT / "hits.tsv",
        ROOT / "holdout.json",
    ]
    provenance = dict(
        method=settings().fingerprint(),
        model_sha256=settings().model.checkpoint_sha256,
        diamond="2.2.9",
        tensorflow="2.20.0",
        families=len({f for fs in data["pfam"].values() for f in fs}),
        reencoded_sequences=len((ROOT / "encoded.txt").read_text().split()),
        draws=DRAWS,
        outcomes=outcomes,
        candidates=len(pool["eligible"]),
        targets=len(data["targets"]),
        previous=len(pool["previous"]),
        reference=len(pool["known"]),
        after_alignment=data["after_alignment"],
        after_family=data["after_family"],
        retained=len(data["reference"]),
        novel=len(data["novel"]),
        sha256={p.as_posix(): sha256_file(p) for p in paths},
    )
    (DEST / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
