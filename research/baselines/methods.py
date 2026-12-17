"""Comparator methods sharing the engine's snapshot, exclusions and candidate pool.

* ``frequency``: naive term frequency (leave-out counts) — sanity baseline.
* ``knn``: ProtT5 cosine k-NN weighted label transfer over all terms (native candidates).
* ``knn_candidates``: the same scores restricted to ProtLoom's candidate pool (controlled).
* ``lightgbm``: supervised gradient boosting on the *same* pair features and candidates,
  trained on reference pseudo-queries (no benchmark targets, no future labels).
* external TSVs (BLAST transfer, PROTEA, PU-GO): imported only from authentic outputs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from protloom.config import SelectionPolicy
from protloom.engine.candidates import generate_candidates
from protloom.engine.knowledge import KnownTerm
from protloom.engine.pipeline import AspectInputs, Engine, EngineQuery
from protloom.ontology import ROOTS, Aspect

if TYPE_CHECKING:
    from lightgbm import LGBMClassifier

Scores = dict[str, float]


def frequency(engine: Engine, query: EngineQuery, aspect: Aspect, top: int = 500) -> Scores:
    state = engine.request_state(query)
    cols = state.aspect_cols(aspect)
    freq = state.term_counts(cols) / max(state.annotated_total(aspect), 1)
    order = np.argsort(-freq, kind="stable")[:top]
    ids = engine.snapshot.term_ids
    return {
        str(ids[cols[i]]): float(freq[i])
        for i in order
        if freq[i] > 0 and str(ids[cols[i]]) not in ROOTS
    }


def knn(
    engine: Engine,
    query: EngineQuery,
    aspect: Aspect,
    k: int = 10,
    restrict_to_candidates: bool = False,
) -> Scores:
    state = engine.request_state(query)
    snap = engine.snapshot
    rows = state.query_neighbors.rows[0][:k]
    sims = state.query_neighbors.similarities[0][:k]
    valid = rows >= 0
    weights = np.maximum(sims[valid], 0.0)
    if not valid.any() or weights.sum() <= 0:
        return {}
    cols = state.aspect_cols(aspect)
    if restrict_to_candidates:
        cols = np.asarray(
            [c.col for c in generate_candidates(state, aspect).candidates], dtype=np.int64
        )
        if not cols.size:
            return {}
    labels = snap.labels.propagated[rows[valid]][:, cols]
    scores = np.asarray(labels.T @ weights).ravel() / weights.sum()
    return {
        str(snap.term_ids[cols[i]]): float(scores[i])
        for i in np.flatnonzero(scores > 0)
        if str(snap.term_ids[cols[i]]) not in ROOTS
    }


@dataclass
class LightGBMBaseline:
    """Supervised comparator on ProtLoom's pair features (same candidates and schema)."""

    engine: Engine
    n_pseudo_queries: int = 100
    seed: int = 0
    models: dict[Aspect, LGBMClassifier] = field(default_factory=dict)
    training_seconds: dict[str, float] = field(default_factory=dict)
    training_rows: dict[str, int] = field(default_factory=dict)

    def fit(self, excluded_accessions: set[str]) -> None:
        """Train one model per aspect on fixed-policy contexts of reference pseudo-queries
        (pre-cutoff reference only; benchmark targets are excluded)."""
        import lightgbm

        snap = self.engine.snapshot
        rng = np.random.default_rng(self.seed)
        records = snap.store.proteins_by_rows(list(range(len(snap.vectors))))
        candidates = [r for r, rec in records.items() if rec.accession not in excluded_accessions]
        for aspect in Aspect:
            start = time.perf_counter()
            pool = [r for r in candidates if snap.aspect_annotated[aspect][r]]
            chosen = rng.choice(pool, size=min(self.n_pseudo_queries, len(pool)), replace=False)
            xs, ys = [], []
            for row in chosen:
                query = pseudo_query(self.engine, int(row), aspect, self.seed)
                prepared = self.engine.prepare_aspect(
                    self.engine.request_state(query), aspect, SelectionPolicy.FIXED
                )
                if isinstance(prepared, AspectInputs):
                    for x, y in prepared.contexts:
                        xs.append(x)
                        ys.append(y)
            if not xs:
                continue
            x, y = np.vstack(xs), np.concatenate(ys)
            model = lightgbm.LGBMClassifier(
                n_estimators=200,
                num_leaves=31,
                learning_rate=0.05,
                random_state=self.seed,
                verbose=-1,
            )
            model.fit(x, y)
            self.models[aspect] = model
            self.training_seconds[aspect.value] = time.perf_counter() - start
            self.training_rows[aspect.value] = len(y)

    def __call__(self, engine: Engine, query: EngineQuery, aspect: Aspect) -> Scores:
        model = self.models.get(aspect)
        if model is None:
            return {}
        prepared = engine.prepare_aspect(engine.request_state(query), aspect, SelectionPolicy.FIXED)
        if not isinstance(prepared, AspectInputs):
            return {}
        proba = np.asarray(model.predict_proba(prepared.x_query))[:, list(model.classes_).index(1)]
        return {c.go_id: float(s) for c, s in zip(prepared.candidates, proba, strict=True)}


def pseudo_query(engine: Engine, row: int, aspect: Aspect, seed: int) -> EngineQuery:
    """A reference protein posed as a PK query with half of its in-aspect terms visible."""
    snap = engine.snapshot
    record = snap.store.proteins_by_rows([row])[row]
    direct = [str(snap.term_ids[c]) for c in snap.labels.direct[row].indices]
    rng = np.random.default_rng(seed + row)
    known = [t for t in direct if snap.ontology.aspect(t) != aspect or rng.random() < 0.5]
    return EngineQuery(
        vector=snap.vectors.vectors(np.asarray([row]))[0],
        sequence=snap.store.sequence(record.protein_id),
        aspects=[aspect],
        known=[KnownTerm(t, 1.0) for t in known],
        accession=record.accession,
        limit=None,
    )


def read_external(path: Path, method: str) -> dict[str, Scores]:
    """Import authentic external predictions (``protein GO score``), validating format."""
    out: dict[str, Scores] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        parts = line.split()
        if not parts or line.startswith("#"):
            continue
        if len(parts) < 3 or not parts[1].startswith("GO:"):
            raise ValueError(f"{method}: malformed line {n} in {path.name}")
        score = float(parts[2])
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"{method}: score out of [0, 1] on line {n}")
        out.setdefault(parts[0], {})[parts[1]] = score
    return out
