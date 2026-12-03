import json

import pytest

from protloom.data.snapshots import sha256_file
from protloom.data.taxonomy import FILES, prepare_taxonomy
from protloom.ontology import (
    ROOTS,
    Aspect,
    EvidenceGroup,
    Ontology,
    OntologyError,
    evidence_group,
    is_policy_positive,
)

OBO = """format-version: 1.2
data-version: releases/2026-01-01

[Term]
id: GO:0008150
name: biological_process
namespace: biological_process

[Term]
id: GO:0000001
name: parent process
namespace: biological_process
is_a: GO:0008150 ! biological_process

[Term]
id: GO:0000002
name: child process
namespace: biological_process
alt_id: GO:0000099
is_a: GO:0000001

[Term]
id: GO:0000003
name: part process
namespace: biological_process
relationship: part_of GO:0000002

[Term]
id: GO:0000004
name: regulated
namespace: biological_process
is_a: GO:0008150
relationship: regulates GO:0000003

[Term]
id: GO:0000005
name: obsolete with replacement
namespace: biological_process
is_obsolete: true
replaced_by: GO:0000002

[Term]
id: GO:0000006
name: obsolete with consider
namespace: biological_process
is_obsolete: true
consider: GO:0000001
consider: GO:0000002

[Typedef]
id: part_of
name: part of
"""


@pytest.fixture(scope="module")
def ontology() -> Ontology:
    return Ontology.from_lines(OBO.splitlines())


def test_header_and_terms(ontology):
    assert ontology.data_version == "releases/2026-01-01"
    assert ontology.terms["GO:0000002"].aspect == Aspect.BP


def test_closure_uses_only_is_a_and_part_of(ontology):
    assert ontology.ancestors("GO:0000003") == {"GO:0000002", "GO:0000001", "GO:0008150"}
    # regulates is never propagated
    assert ontology.ancestors("GO:0000004") == {"GO:0008150"}
    assert "GO:0000004" not in ontology.ancestors("GO:0000003")


def test_entails_and_leaves(ontology):
    assert ontology.entails("GO:0000003", "GO:0000001")
    assert not ontology.entails("GO:0000001", "GO:0000003")
    assert ontology.leaves({"GO:0000001", "GO:0000003", "GO:0008150"}) == {"GO:0000003"}


def test_canonical_mapping(ontology):
    assert ontology.canonical("go:0000099") == "GO:0000002"  # alt_id
    assert ontology.canonical("GO:0000005") == "GO:0000002"  # single replaced_by
    with pytest.raises(OntologyError):
        ontology.canonical("GO:0000006")  # consider-only: ambiguous, never guessed
    with pytest.raises(OntologyError):
        ontology.canonical("GO:7777777")
    with pytest.raises(OntologyError):
        ontology.canonical("GO:12")


def test_depth_and_roots(ontology):
    assert ontology.depth["GO:0008150"] == 0
    assert ontology.depth["GO:0000003"] == 3
    assert ontology.is_root("GO:0008150")
    assert "GO:0008150" in ROOTS


@pytest.mark.parametrize(
    ("code", "relation", "negated", "policy", "expected"),
    [
        ("IDA", "enables", False, "experimental", True),
        ("HDA", "enables", False, "experimental", True),
        ("IEA", "enables", False, "experimental", False),
        ("ND", "enables", False, "experimental", False),
        ("IDA", "enables", True, "experimental", False),
        ("IDA", "colocalizes_with", False, "experimental", False),
        ("TAS", "involved_in", False, "experimental", False),
        ("TAS", "involved_in", False, "experimental_curated", True),
    ],
)
def test_positive_policy(code, relation, negated, policy, expected):
    assert is_policy_positive(code, relation, negated, policy) is expected


def test_evidence_groups():
    assert evidence_group("iea") == EvidenceGroup.ELECTRONIC
    assert evidence_group("IBA") == EvidenceGroup.PHYLOGENETIC
    assert evidence_group("XYZ") is None


def test_pinned_taxon_constraints_are_inherited_and_date_checked(tmp_path):
    onto = Ontology.from_lines(
        """format-version: 1.2
data-version: releases/2022-01-01
[Term]
id: GO:0000001
name: parent
namespace: biological_process
[Term]
id: GO:0000002
name: child
namespace: biological_process
is_a: GO:0000001
""".splitlines()
    )
    sources = [
        "[Term]\nid: GO:0000001\nrelationship: RO:0002162 NCBITaxon_Union:0000001",
        "[Term]\nid: NCBITaxon_Union:0000001\nunion_of: NCBITaxon:2\nunion_of: NCBITaxon:3",
        "1 | 1 |\n2 | 1 |\n3 | 1 |\n4 | 2 |\n5 | 1 |",
        "9 | 4 |",
    ]
    meta = {}
    for name, content in zip(FILES, sources, strict=True):
        path = tmp_path / name
        path.write_text(content)
        meta[name] = {
            "release": "2022-01-01",
            "sha256": sha256_file(path),
            "url": f"https://example.org/{name}",
        }
    (tmp_path / "taxonomy-sources.json").write_text(json.dumps(meta))
    tax, _, _ = prepare_taxonomy(tmp_path, onto, [3, 4, 5, 9], "2022-01-01")
    assert [tax.decide(onto, "GO:0000002", t) for t in (3, 4, 9, 5, None)] == [
        "compatible",
        "compatible",
        "compatible",
        "incompatible",
        "unknown",
    ]
    assert not prepare_taxonomy(tmp_path, onto, [4], "2021-01-01")[0].available
    (tmp_path / FILES[0]).write_text("changed")
    assert not prepare_taxonomy(tmp_path, onto, [4], None)[0].available
