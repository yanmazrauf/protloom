"""Pinned GO computed taxon constraints and NCBI lineages for snapshot organisms."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from protloom.ontology import GO_ID, Ontology, OntologyError, _obo_stanzas

TaxonDecision = Literal["compatible", "incompatible", "unknown"]
FILES = ("go-computed-taxon-constraints.obo", "go-taxon-groupings.obo", "nodes.dmp", "merged.dmp")
RELATIONS: dict[str, Literal["only", "never"]] = {
    "RO:0002160": "only",
    "only_in_taxon": "only",
    "RO:0002162": "only",
    "in_taxon": "only",
    "RO:0002161": "never",
    "never_in_taxon": "never",
}


class TaxonConstraints(BaseModel):
    version: Literal["go-ncbi-v1"] = "go-ncbi-v1"
    # Each positive restriction has its own scope. Union members within a scope are alternatives.
    rules: dict[str, list[tuple[Literal["only", "never"], list[int]]]] = Field(default_factory=dict)
    lineages: dict[int, list[int]] = Field(default_factory=dict)
    unresolved: set[str] = Field(default_factory=set)
    available: bool = False

    def decide(self, ontology: Ontology, term: str, taxon: int | None) -> TaxonDecision:
        if not self.available or taxon is None or taxon not in self.lineages:
            return "unknown"
        try:
            canonical = ontology.canonical(term)
        except OntologyError:
            return "unknown"
        ancestors = ontology.ancestors(canonical) | {canonical}
        if not ancestors.isdisjoint(self.unresolved):
            return "unknown"
        lineage = set(self.lineages[taxon])
        restrictions = [
            (kind, frozenset(ids)) for go in ancestors for kind, ids in self.rules.get(go, [])
        ]
        allowed = {group for k, group in restrictions if k == "only"}
        forbidden = {group for k, group in restrictions if k == "never"}
        if allowed & forbidden:
            return "unknown"
        if any(lineage & group for group in forbidden):
            return "incompatible"
        for group in allowed:
            if lineage.isdisjoint(group):
                # An annotation known only to a broad taxon cannot be rejected
                # when one of its possible descendants is allowed.
                if any(lineage <= set(self.lineages.get(member, [])) for member in group):
                    return "unknown"
                return "incompatible"
        return "compatible"


def _pairs(path: Path) -> dict[int, int]:
    with path.open(encoding="utf-8") as handle:
        return {
            int(parts[0]): int(parts[1])
            for line in handle
            if (parts := line.split("|")) and line.strip()
        }


def prepare_taxonomy(directory: Path, ontology: Ontology, taxa: Iterable[int], cutoff: str | None):
    """Build only from a locally pinned source quartet beside the ontology. No network."""
    from protloom.data.snapshots import SourceRecord, sha256_file

    metadata = directory / "taxonomy-sources.json"
    if not metadata.is_file():
        return TaxonConstraints(), [], "unavailable: no pinned taxonomy sources"
    records: list[SourceRecord] = []
    try:
        entries = json.loads(metadata.read_text(encoding="utf-8"))
        for name in FILES:
            entry = entries[name]
            release = date.fromisoformat(entry["release"])
            if cutoff and release > date.fromisoformat(cutoff):
                raise ValueError("source release is later than the snapshot cutoff")
            if name.endswith(".obo"):
                # The GO archive release date can differ from go-basic's data-version.
                pinned_ontology = entry.get("ontology_sha256")
                if pinned_ontology:
                    if sha256_file(directory / "go-basic.obo") != pinned_ontology:
                        raise ValueError("GO constraints belong to a different ontology")
                elif ontology.data_version.split("/")[-1] != release.isoformat():
                    raise ValueError("GO constraint release differs from the ontology")
            if (
                not entry["url"].startswith("https://")
                or sha256_file(directory / name) != entry["sha256"]
            ):
                raise ValueError("source identity or checksum mismatch")
            records.append(
                SourceRecord(
                    name=name, url=entry["url"], sha256=entry["sha256"], release=release.isoformat()
                )
            )
        if entries["nodes.dmp"]["release"] != entries["merged.dmp"]["release"]:
            raise ValueError("NCBI taxonomy releases differ")
        return _compile(directory, ontology, taxa), records, "available"
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return TaxonConstraints(), records, f"unavailable: {type(exc).__name__}: {exc}"


def _compile(directory: Path, ontology: Ontology, taxa: Iterable[int]) -> TaxonConstraints:
    parents = _pairs(directory / "nodes.dmp")
    merged = _pairs(directory / "merged.dmp")
    if parents.get(1) != 1:
        raise ValueError("NCBI taxonomy root missing")
    groups: dict[str, list[str]] = {}
    with (directory / FILES[1]).open(encoding="utf-8") as handle:
        for stanza, tags in _obo_stanzas(handle):
            if stanza == "Term" and "union_of" in tags:
                groups[tags["id"][0]] = tags["union_of"]
    constraints = TaxonConstraints(available=True)
    needed = set(taxa)
    with (directory / FILES[0]).open(encoding="utf-8") as handle:
        for stanza, tags in _obo_stanzas(handle):
            term = tags.get("id", [""])[0]
            if stanza != "Term" or not GO_ID.fullmatch(term) or term not in ontology.terms:
                continue
            for value in tags.get("property_value", []) + tags.get("relationship", []):
                parts = value.split()
                relation = RELATIONS.get(parts[0])
                if relation is None:
                    if "taxon" in value.lower():
                        constraints.unresolved.add(term)
                    continue
                target = parts[1]
                members = groups.get(target, [target])
                if not all(m.startswith("NCBITaxon:") and m[10:].isdigit() for m in members):
                    constraints.unresolved.add(term)
                    continue
                ids = [merged.get(int(m.split(":")[1]), int(m.split(":")[1])) for m in members]
                needed.update(ids)
                constraints.rules.setdefault(term, []).append((relation, ids))
    if not constraints.rules:
        raise ValueError("no recognized computed GO constraints")

    def lineage(taxon: int) -> list[int]:
        node = taxon
        seen: set[int] = set()
        while node not in seen:
            seen.add(node)
            if node in merged:
                node = merged[node]
            elif node == 1:
                return sorted(seen)
            elif node in parents:
                node = parents[node]
            else:
                break
        return []

    for taxon in needed:
        path = lineage(taxon)
        if path:
            constraints.lineages[taxon] = path
    for term, rules in constraints.rules.items():
        if any(t not in constraints.lineages for _, ids in rules for t in ids):
            constraints.unresolved.add(term)
    return constraints
