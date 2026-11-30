"""Gene Ontology graph, identifier normalization and annotation evidence semantics.

Positive annotations propagate only along ``is_a`` and ``part_of`` (the relations used by
the CAFA evaluator); other edge types in ``go-basic.obo`` are kept for display but never
used to infer positives. ``NOT`` annotations are never propagated upward as positives.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from pathlib import Path

GO_ID = re.compile(r"^GO:\d{7}$")
PROPAGATION_RELATIONS = frozenset({"is_a", "part_of"})


class Aspect(StrEnum):
    MF = "MF"
    BP = "BP"
    CC = "CC"

    @property
    def namespace(self) -> str:
        return _NAMESPACE[self]

    @property
    def root(self) -> str:
        return _ROOT[self]

    @classmethod
    def from_namespace(cls, namespace: str) -> Aspect:
        return _ASPECT_BY_NAMESPACE[namespace]

    @classmethod
    def from_gaf(cls, code: str) -> Aspect:
        return {"F": cls.MF, "P": cls.BP, "C": cls.CC}[code]


_NAMESPACE = {
    Aspect.MF: "molecular_function",
    Aspect.BP: "biological_process",
    Aspect.CC: "cellular_component",
}
_ASPECT_BY_NAMESPACE = {v: k for k, v in _NAMESPACE.items()}
_ROOT = {Aspect.MF: "GO:0003674", Aspect.BP: "GO:0008150", Aspect.CC: "GO:0005575"}
ROOTS = frozenset(_ROOT.values())


class EvidenceGroup(StrEnum):
    EXPERIMENTAL = "experimental"
    CURATED_STATEMENT = "curated_statement"
    PHYLOGENETIC = "phylogenetic"
    COMPUTATIONAL = "computational"
    ELECTRONIC = "electronic"
    AUTHOR_STATEMENT = "author_statement"
    NO_DATA = "no_data"
    USER_ASSUMPTION = "user_assumption"


_EVIDENCE_GROUPS: dict[str, EvidenceGroup] = {
    **dict.fromkeys(
        ["EXP", "IDA", "IPI", "IMP", "IGI", "IEP", "HTP", "HDA", "HMP", "HGI", "HEP"],
        EvidenceGroup.EXPERIMENTAL,
    ),
    **dict.fromkeys(["TAS", "IC"], EvidenceGroup.CURATED_STATEMENT),
    **dict.fromkeys(["IBA", "IBD", "IKR", "IRD"], EvidenceGroup.PHYLOGENETIC),
    **dict.fromkeys(["ISS", "ISO", "ISA", "ISM", "IGC", "RCA"], EvidenceGroup.COMPUTATIONAL),
    "IEA": EvidenceGroup.ELECTRONIC,
    "NAS": EvidenceGroup.AUTHOR_STATEMENT,
    "ND": EvidenceGroup.NO_DATA,
}

#: Reliability coefficient ``e`` in [0, 1] used by the knowledge-state scalar. These are
#: documented heuristics for context allocation, not calibrated probabilities.
EVIDENCE_RELIABILITY: dict[EvidenceGroup, float] = {
    EvidenceGroup.EXPERIMENTAL: 1.0,
    EvidenceGroup.CURATED_STATEMENT: 0.9,
    EvidenceGroup.USER_ASSUMPTION: 0.8,
    EvidenceGroup.PHYLOGENETIC: 0.7,
    EvidenceGroup.COMPUTATIONAL: 0.6,
    EvidenceGroup.AUTHOR_STATEMENT: 0.5,
    EvidenceGroup.ELECTRONIC: 0.5,
    EvidenceGroup.NO_DATA: 0.0,
}

POSITIVE_POLICIES: dict[str, frozenset[EvidenceGroup]] = {
    "experimental": frozenset({EvidenceGroup.EXPERIMENTAL}),
    "experimental_curated": frozenset(
        {EvidenceGroup.EXPERIMENTAL, EvidenceGroup.CURATED_STATEMENT}
    ),
}

#: GAF relations that do not assert that the gene product itself has the function.
NON_ASSERTING_RELATIONS = frozenset({"colocalizes_with"})


def evidence_group(code: str) -> EvidenceGroup | None:
    return _EVIDENCE_GROUPS.get(code.upper())


def is_policy_positive(evidence_code: str, relation: str, negated: bool, policy: str) -> bool:
    """Whether a single annotation counts as a positive label under ``policy``.

    ND never counts; NOT-qualified and non-asserting relations never count.
    """
    group = evidence_group(evidence_code)
    return (
        not negated
        and group is not None
        and group in POSITIVE_POLICIES[policy]
        and relation not in NON_ASSERTING_RELATIONS
    )


class OntologyError(ValueError):
    """Raised for unknown, malformed or ambiguous GO identifiers."""


@dataclass(frozen=True)
class Term:
    id: str
    name: str
    namespace: str
    definition: str = ""
    obsolete: bool = False
    replaced_by: tuple[str, ...] = ()
    consider: tuple[str, ...] = ()

    @property
    def aspect(self) -> Aspect:
        return Aspect.from_namespace(self.namespace)


@dataclass
class Ontology:
    terms: dict[str, Term]
    edges: list[tuple[str, str, str]]  # (child, parent, relation)
    alt_ids: dict[str, str] = field(default_factory=dict)
    data_version: str = ""

    @classmethod
    def from_obo(cls, path: Path) -> Ontology:
        with path.open(encoding="utf-8") as handle:
            return cls.from_lines(handle)

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> Ontology:
        terms: dict[str, Term] = {}
        edges: list[tuple[str, str, str]] = []
        alt_ids: dict[str, str] = {}
        data_version = ""
        for stanza_type, tags in _obo_stanzas(lines):
            if stanza_type is None:
                data_version = tags.get("data-version", [""])[0]
                continue
            if stanza_type != "Term" or "id" not in tags:
                continue
            term_id = tags["id"][0]
            if not GO_ID.match(term_id):
                continue
            obsolete = tags.get("is_obsolete", ["false"])[0] == "true"
            terms[term_id] = Term(
                id=term_id,
                name=tags.get("name", [""])[0],
                namespace=tags.get("namespace", [""])[0],
                definition=_unquote(tags.get("def", [""])[0]),
                obsolete=obsolete,
                replaced_by=tuple(tags.get("replaced_by", [])),
                consider=tuple(tags.get("consider", [])),
            )
            for alt in tags.get("alt_id", []):
                alt_ids[alt] = term_id
            if obsolete:
                continue
            for parent in tags.get("is_a", []):
                edges.append((term_id, parent.split()[0], "is_a"))
            for rel in tags.get("relationship", []):
                parts = rel.split()
                if len(parts) >= 2:
                    edges.append((term_id, parts[1], parts[0]))
        edges = [e for e in edges if e[1] in terms]
        return cls(terms=terms, edges=edges, alt_ids=alt_ids, data_version=data_version)

    @cached_property
    def _parents(self) -> dict[str, tuple[str, ...]]:
        parents: dict[str, list[str]] = {}
        for child, parent, relation in self.edges:
            if relation in PROPAGATION_RELATIONS:
                parents.setdefault(child, []).append(parent)
        return {k: tuple(sorted(set(v))) for k, v in parents.items()}

    @cached_property
    def _children(self) -> dict[str, tuple[str, ...]]:
        children: dict[str, list[str]] = {}
        for child, parents in self._parents.items():
            for parent in parents:
                children.setdefault(parent, []).append(child)
        return {k: tuple(sorted(v)) for k, v in children.items()}

    @cached_property
    def _ancestor_cache(self) -> dict[str, frozenset[str]]:
        return {}

    def parents(self, go_id: str) -> tuple[str, ...]:
        return self._parents.get(go_id, ())

    def children(self, go_id: str) -> tuple[str, ...]:
        return self._children.get(go_id, ())

    def ancestors(self, go_id: str) -> frozenset[str]:
        """Strict ancestors along propagation relations (excludes ``go_id``)."""
        cache = self._ancestor_cache
        if go_id in cache:
            return cache[go_id]
        seen: set[str] = set()
        stack = list(self.parents(go_id))
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(self.parents(node))
        result = frozenset(seen)
        cache[go_id] = result
        return result

    def closure(self, go_ids: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for go_id in go_ids:
            out.add(go_id)
            out |= self.ancestors(go_id)
        return out

    def entails(self, term: str, target: str) -> bool:
        """True if an annotation to ``term`` implies ``target`` (identity or ancestor)."""
        return term == target or target in self.ancestors(term)

    def leaves(self, go_ids: Iterable[str]) -> set[str]:
        """Non-redundant subset: drop terms implied by another term in the set."""
        ids = set(go_ids)
        implied: set[str] = set()
        for go_id in ids:
            implied |= self.ancestors(go_id)
        return ids - implied

    @cached_property
    def depth(self) -> dict[str, int]:
        """Shortest propagation-path distance from the aspect root (roots have depth 0)."""
        depth: dict[str, int] = {}
        queue = deque((root, 0) for root in ROOTS if root in self.terms)
        while queue:
            node, d = queue.popleft()
            if node in depth:
                continue
            depth[node] = d
            queue.extend((child, d + 1) for child in self.children(node))
        return depth

    def canonical(self, go_id: str) -> str:
        """Map an identifier to its current primary term.

        Alternate IDs map to their primary term; obsolete terms map only through a single
        ``replaced_by``. Anything else (unknown, obsolete with only ``consider`` or several
        replacements) raises :class:`OntologyError` rather than guessing.
        """
        go_id = go_id.strip().upper()
        if not GO_ID.match(go_id):
            raise OntologyError(f"Malformed GO identifier: {go_id!r}")
        go_id = self.alt_ids.get(go_id, go_id)
        term = self.terms.get(go_id)
        if term is None:
            raise OntologyError(f"Unknown GO term: {go_id}")
        if term.obsolete:
            replacements = [r for r in term.replaced_by if r in self.terms]
            if len(replacements) == 1 and not self.terms[replacements[0]].obsolete:
                return replacements[0]
            raise OntologyError(f"Obsolete GO term without a unique replacement: {go_id}")
        return go_id

    def aspect(self, go_id: str) -> Aspect:
        return self.terms[go_id].aspect

    def is_root(self, go_id: str) -> bool:
        return go_id in ROOTS


def _unquote(value: str) -> str:
    if value.startswith('"'):
        end = value.find('"', 1)
        return value[1:end] if end > 0 else value[1:]
    return value


def _obo_stanzas(lines: Iterable[str]) -> Iterator[tuple[str | None, dict[str, list[str]]]]:
    """Yield ``(stanza_type, tags)``; the header stanza has type ``None``."""
    stanza_type: str | None = None
    tags: dict[str, list[str]] = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("[") and line.endswith("]"):
            yield stanza_type, tags
            stanza_type, tags = line[1:-1], {}
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        value = value.strip()
        if " ! " in value:
            value = value.split(" ! ", 1)[0].strip()
        tags.setdefault(key.strip(), []).append(value)
    yield stanza_type, tags
