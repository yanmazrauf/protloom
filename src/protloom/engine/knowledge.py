"""Visible knowledge state of a query and leakage-safe simulated knowledge for references.

This estimates what is *visible*, not biological completeness: ``k`` is not a fraction of
all functions of a protein.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from protloom.ontology import ROOTS, Aspect, Ontology


class Category(StrEnum):
    """Per-aspect visible-knowledge category, following the CAFA definitions:
    NK = no visible positives in any aspect; LK = none in this aspect but some in another;
    PK = some in this aspect."""

    NK = "NK"
    LK = "LK"
    PK = "PK"


@dataclass(frozen=True)
class KnownTerm:
    go_id: str
    reliability: float  # evidence reliability coefficient in [0, 1]


@dataclass(frozen=True)
class VisibleKnowledge:
    closure: Mapping[Aspect, frozenset[str]]  # positive closure, roots removed
    leaves: Mapping[Aspect, frozenset[str]]  # non-redundant visible terms
    reliability: float  # e in [0, 1]; 0 when nothing is visible

    def category(self, aspect: Aspect) -> Category:
        if self.leaves[aspect]:
            return Category.PK
        if any(self.leaves[a] for a in Aspect if a != aspect):
            return Category.LK
        return Category.NK

    def terms(self) -> frozenset[str]:
        return frozenset().union(*self.closure.values())

    def other_count(self, aspect: Aspect) -> int:
        return sum(len(self.leaves[a]) for a in Aspect if a != aspect)


def visible_from_terms(
    ontology: Ontology, terms: Iterable[str], reliability: float = 1.0
) -> VisibleKnowledge:
    by_aspect: dict[Aspect, set[str]] = {a: set() for a in Aspect}
    for go_id in terms:
        by_aspect[ontology.aspect(go_id)].add(go_id)
    closure = {a: frozenset(ontology.closure(t) - ROOTS) for a, t in by_aspect.items()}
    leaves = {a: frozenset(ontology.leaves(t) - ROOTS) for a, t in by_aspect.items()}
    any_visible = any(leaves.values())
    return VisibleKnowledge(closure, leaves, reliability if any_visible else 0.0)


def query_knowledge(ontology: Ontology, known: Iterable[KnownTerm]) -> VisibleKnowledge:
    """Knowledge state K of a query from observed positives and user assumptions.

    ``e`` is the mean reliability of the non-redundant visible terms.
    """
    known = list(known)
    base = visible_from_terms(ontology, [k.go_id for k in known])
    leaves = frozenset().union(*base.leaves.values())
    weights = [k.reliability for k in known if k.go_id in leaves]
    e = sum(weights) / len(weights) if weights else 0.0
    return VisibleKnowledge(base.closure, base.leaves, e)


def knowledge_scalar(knowledge: VisibleKnowledge, aspect: Aspect, n_ref: float) -> float:
    """``k = min(1, log(1+n)/log(1+n_ref)) * e`` with ``n`` non-redundant terms in aspect."""
    n = len(knowledge.leaves[aspect])
    if n == 0:
        return 0.0
    return min(1.0, math.log1p(n) / math.log1p(max(n_ref, 1.0))) * knowledge.reliability


def similarity_scalar(top_cosine: float, low: float, high: float) -> float:
    """``s`` = top eligible neighbor cosine linearly rescaled to [0, 1] between the
    reference-estimated 10th/90th percentiles; 0 when no neighbor is available."""
    if not math.isfinite(top_cosine):
        return 0.0
    return min(1.0, max(0.0, (top_cosine - low) / max(high - low, 1e-6)))


def _unit_hash(*parts: object) -> float:
    digest = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def simulated_visible(
    ontology: Ontology,
    direct_terms: Iterable[str],
    target: str | None,
    aspect: Aspect,
    category: Category,
    *,
    seed: int,
    protein_key: int,
) -> VisibleKnowledge:
    """Visible knowledge of a reference protein for row ``(protein, target)``.

    1. Hide the target partition: drop every asserted annotation that entails ``target``
       (the target itself and its descendants), then recompute the closure from what
       remains, so ancestors survive only if other annotations support them.
    2. Apply a deterministic mask matching the query category. The mask depends only on
       ``(seed, protein, aspect)`` and per-term hashes, never on the row label: PK keeps
       each in-aspect term with a protein-specific probability in [0.25, 0.75].
    """
    kept: list[str] = []
    keep_fraction = 0.25 + 0.5 * _unit_hash(seed, protein_key, aspect.value)
    for go_id in direct_terms:
        term_aspect = ontology.aspect(go_id)
        if term_aspect == aspect:
            if target is not None and ontology.entails(go_id, target):
                continue
            if category != Category.PK:
                continue
            if _unit_hash(seed, protein_key, go_id) >= keep_fraction:
                continue
        elif category == Category.NK:
            continue
        kept.append(go_id)
    return visible_from_terms(ontology, kept)
