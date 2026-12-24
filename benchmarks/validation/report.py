"""Compare complete rankings with identical ontology and known-term exclusions."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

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
    outcome_path,
    settings,
    split_families,
)
from protloom.data.snapshots import sha256_file
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError

LOCAL = (
    "protloom",
    "previous",
    "knn",
    "transfer",
    "tabicl",
    "without_annotation",
    "without_sequence",
)
NEURAL = ("mlp", "proteinfer")
METHODS = LOCAL + NEURAL
PREVIOUS = OUT.parent / "previous"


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
    if ids != train or end > "20261011" or targets & (train | prev):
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
    if json.loads((PREVIOUS / "inputs.json").read_text()) != dict(
        hashes, method="919ab79619d1e3d8"
    ):
        raise ValueError("Earlier implementation or evaluation inputs differ")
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
    scores = {m: np.zeros_like(truth, dtype=np.float32) for m in LOCAL}
    for m in NEURAL:
        scores[m] = neural(ROOT / f"{m}.npz", ids, graph, cols)
    for i, p in enumerate(ids):
        t = data["targets"][p][aspect.value]
        truth[i, [cols[g] for g in t]] = True
        row = json.loads((OUT / f"{p}-{aspect.value}.json").read_text())
        prior = json.loads((PREVIOUS / f"{p}-{aspect.value}.json").read_text())
        if row["knn"] != prior["knn"]:
            raise ValueError("Inconsistent nearest-neighbor scores")
        row["previous"] = prior["protloom"]
        for m in LOCAL:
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


def restricted_map(matrix, support, truth):
    """Score a ranking only where the comparison method assigned positive weight."""
    return np.mean(
        [
            average_precision(np.where(available > 0, values, 0), labels)
            for values, available, labels in zip(matrix, support, truth, strict=True)
        ]
    )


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
                        restricted_map(mat[mask], scores["previous"][mask], truth[mask]),
                        restricted_map(mat[mask], scores["protloom"][mask], truth[mask]),
                        np.count_nonzero((mat[mask] > 0) & truth[mask]) / truth[mask].sum(),
                    ]
                )
                if m == "protloom":
                    base, baseline_draws = point, boot
                else:
                    for j, metric in enumerate(["Fmax", "MAP"]):
                        diff = baseline_draws[j] - boot[j]
                        adjusted = ["", ""]
                        if cohort == "all" and m == "previous":
                            tail = 0.05 / 12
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
                    name = f"{p}-{a.value}.json"
                    current = json.loads((OUT / name).read_text())
                    previous = json.loads((PREVIOUS / name).read_text())
                    status = current["outcome"]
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
                            current["seconds"],
                            previous["seconds"],
                            *ap_by_id[p],
                        ]
                    )
        print(a.value, len(ids), flush=True)
    write_table(
        "scores.csv",
        "sample aspect method n clusters positives fmax map coverage "
        "map_on_previous_terms map_on_current_terms reach",
        results,
    )
    write_table(
        "contrasts.csv",
        "sample aspect comparator metric difference low high adjusted_low adjusted_high",
        paired,
    )
    write_table(
        "targets.csv",
        "accession organism aspect novel cluster positives outcome current_s previous_s "
        + " ".join(METHODS),
        individual,
    )
    paths = [
        *sorted(HISTORY.glob("*.gz")),
        SWISS / "go-basic.obo",
        SWISS / "per-protein.h5",
        SWISS / "proteins.fasta.gz",
        Path("benchmarks/validation/excluded.txt"),
        *(outcome_path(n) for n in TAXA),
        HISTORY.parent / "proteinfer.tar.gz",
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
        previous_method="919ab79619d1e3d8",
        previous_commit="806a83f482bcc921f291a12336989a334bd1fafb",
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
    (DEST / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", newline="\n")


if __name__ == "__main__":
    main()
