"""Benchmark inputs in CAFA evaluator formats and the temporal split helpers.

Files (tab-separated, no header):

* ``targets.tsv``: ``protein``
* ``known.tsv``: ``protein  GO`` annotations visible at the cutoff ``t0`` (CAFA ``known``)
* ``ground_truth.tsv``: ``protein  GO`` annotations gained after ``t0`` (CAFA ground truth)

``make_temporal_benchmark`` derives these from a *later* GAF and a cutoff when official
historical CAFA files are unavailable; such cohorts must be reported as a controlled
retrospective subset, not as the official CAFA5 benchmark.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from protloom.data.preparation import iter_gaf
from protloom.ontology import ROOTS, Aspect, Ontology, OntologyError, is_policy_positive


@dataclass
class Benchmark:
    targets: list[str]
    known: dict[str, set[str]]
    ground_truth: dict[str, set[str]]

    def category(self, protein: str, aspect: Aspect, ontology: Ontology) -> str:
        """CAFA knowledge category of a target in an aspect at t0."""
        known = self.known.get(protein, set())
        if any(ontology.aspect(t) == aspect for t in known):
            return "PK"
        return "LK" if known else "NK"


def read_pairs(path: Path) -> dict[str, set[str]]:
    pairs: dict[str, set[str]] = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and not line.startswith("#"):
            pairs[parts[0]].add(parts[1])
    return dict(pairs)


def write_pairs(path: Path, pairs: dict[str, set[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{p}\t{t}" for p in sorted(pairs) for t in sorted(pairs[p])]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_benchmark(targets: Path, known: Path, ground_truth: Path) -> Benchmark:
    ids = [
        ln.split()[0]
        for ln in targets.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    return Benchmark(ids, read_pairs(known) if known.exists() else {}, read_pairs(ground_truth))


def make_temporal_benchmark(
    gaf: Path,
    ontology: Ontology,
    cutoff: str,
    end: str,
    out_dir: Path,
    policy: str = "experimental",
) -> Benchmark:
    """Targets gaining policy-positive annotations in ``(cutoff, end]``.

    Ground truth excludes terms already entailed by pre-cutoff knowledge (CAFA PK rule)
    and roots. Dates are ``YYYY-MM-DD``.
    """
    t0, t1 = cutoff.replace("-", ""), end.replace("-", "")
    before: dict[str, set[str]] = defaultdict(set)
    after: dict[str, set[str]] = defaultdict(set)
    for rec in iter_gaf(gaf):
        if not rec.date or not is_policy_positive(
            rec.evidence_code, rec.relation, rec.negated, policy
        ):
            continue
        try:
            go_id = ontology.canonical(rec.go_id)
        except OntologyError:
            continue
        if rec.date <= t0:
            before[rec.accession].add(go_id)
        elif rec.date <= t1:
            after[rec.accession].add(go_id)
    ground_truth: dict[str, set[str]] = {}
    for protein, terms in after.items():
        known_closure = ontology.closure(before.get(protein, set()))
        new = {t for t in terms if t not in known_closure and t not in ROOTS}
        if new:
            ground_truth[protein] = new
    targets = sorted(ground_truth)
    known = {p: before[p] for p in targets if before.get(p)}
    write_pairs(out_dir / "known.tsv", known)
    write_pairs(out_dir / "ground_truth.tsv", ground_truth)
    (out_dir / "targets.tsv").write_text("\n".join(targets) + "\n", encoding="utf-8")
    return Benchmark(targets, known, ground_truth)


def _rank(seed: int, protein: str, go_id: str) -> float:
    digest = hashlib.blake2b(f"{seed}|{protein}|{go_id}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def mask_known(
    benchmark: Benchmark, ontology: Ontology, fraction: float, seed: int
) -> dict[str, set[str]]:
    """Reveal a deterministic, nested fraction of each target's past knowledge.

    Terms are ordered by a per-(protein, term) hash, so the subset at 25% is contained in
    the subset at 50%, etc. Terms entailing any evaluated future target are never revealed.
    """
    revealed: dict[str, set[str]] = {}
    for protein in benchmark.targets:
        future = benchmark.ground_truth.get(protein, set())
        past = [
            t
            for t in ontology.leaves(benchmark.known.get(protein, set()))
            if not any(ontology.entails(t, f) for f in future)
        ]
        past.sort(key=lambda t: _rank(seed, protein, t))
        keep = past[: round(fraction * len(past))]
        if keep:
            revealed[protein] = set(keep)
    return revealed
