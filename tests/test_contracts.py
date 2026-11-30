from pathlib import Path

import pytest
from pydantic import ValidationError

from protloom.config import MethodConfig, RuntimeSettings
from protloom.ontology import Aspect
from protloom.schemas import ProteinQuery, normalize_sequence

REPO = Path(__file__).resolve().parents[1]


def test_versioned_config_matches_model_defaults():
    assert MethodConfig.from_toml(REPO / "configs" / "method.toml") == MethodConfig()


def test_costly_and_public_capabilities_default_off(monkeypatch):
    for name in ("PROTLOOM_PREDICTION_ENABLED", "PROTLOOM_PUBLIC_SERVING", "PROTLOOM_ENV"):
        monkeypatch.delenv(name, raising=False)
    settings = RuntimeSettings.from_env()
    assert not settings.prediction_enabled
    assert not settings.public_serving
    assert settings.access_token is None


def test_research_environment_disables_live_providers(monkeypatch):
    monkeypatch.setenv("PROTLOOM_ENV", "research")
    monkeypatch.setenv("PROTLOOM_LIVE_PROVIDERS", "1")
    assert not RuntimeSettings.from_env().live_providers


def test_weak_access_token_rejected():
    with pytest.raises(ValidationError):
        RuntimeSettings(access_token="short")


@pytest.mark.parametrize("accession", ["P69905", "Q6GZX4", "A0A023GPI8", "P69905-2"])
def test_valid_accessions(accession):
    assert ProteinQuery(accession=accession.lower()).accession == accession


@pytest.mark.parametrize("accession", ["P6990", "12345", "P69905X", "GO:0005515"])
def test_invalid_accessions(accession):
    with pytest.raises(ValidationError):
        ProteinQuery(accession=accession)


def test_exactly_one_identifier():
    with pytest.raises(ValidationError):
        ProteinQuery()
    with pytest.raises(ValidationError):
        ProteinQuery(accession="P69905", sequence="MKVL" * 10)
    with pytest.raises(ValidationError):
        ProteinQuery(accession="P69905", organism="Homo sapiens")


def test_sequence_normalization_keeps_special_residues_and_never_truncates():
    raw = ">sp|X|Y some header\nmkv lu\nZOBX*\n"
    assert normalize_sequence(raw) == "MKVLUZOBX"
    long = "A" * 10000
    assert normalize_sequence(long) == long


@pytest.mark.parametrize("raw", [">a\nMKV\n>b\nMKV", "MKV1", "", "MKV\n>header"])
def test_malformed_sequences_rejected(raw):
    with pytest.raises(ValueError):
        normalize_sequence(raw)


def test_assumptions_validated_and_deduplicated():
    q = ProteinQuery(accession="P69905", assumptions=["go:0005515", "GO:0005515"])
    assert q.assumptions == ["GO:0005515"]
    with pytest.raises(ValidationError):
        ProteinQuery(accession="P69905", assumptions=["GO:123"])


def test_aspects_ordered_and_non_empty():
    assert ProteinQuery(accession="P69905", aspects=["CC", "MF"]).aspects == [Aspect.MF, Aspect.CC]
    with pytest.raises(ValidationError):
        ProteinQuery(accession="P69905", aspects=[])
