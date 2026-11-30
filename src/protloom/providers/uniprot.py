"""UniProt REST client for identity resolution of public proteins (product mode only).

Only the queried accession or name is sent. User-supplied sequences are never sent here.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import httpx

from protloom.schemas import ProteinCandidate, normalize_sequence

log = logging.getLogger(__name__)

BASE_URL = "https://rest.uniprot.org"
_SEARCH_FIELDS = "accession,id,protein_name,gene_primary,organism_name,organism_id,length,reviewed"
_UNSAFE = re.compile(r"[^A-Za-z0-9 .,_/()'+-]")


class ProviderUnavailableError(RuntimeError):
    """A live provider could not be reached or returned an unusable response.

    Callers must report this as unavailability, never as an empty result.
    """


@dataclass(frozen=True)
class UniProtEntry:
    accession: str
    entry_name: str | None
    protein_name: str | None
    gene: str | None
    organism: str | None
    taxon_id: int | None
    reviewed: bool
    sequence: str


def request_json(
    client: httpx.Client, url: str, params: dict[str, str | int], retries: int, provider: str
) -> httpx.Response:
    """GET with bounded, logged retries on timeouts and 5xx; 4xx responses are returned."""
    for attempt in range(1, retries + 2):
        try:
            response = client.get(url, params=params, headers={"Accept": "application/json"})
        except httpx.TransportError as exc:
            log.warning("%s request failed (attempt %d): %s", provider, attempt, type(exc).__name__)
        else:
            if response.status_code < 500 and response.status_code != 429:
                return response
            log.warning("%s returned HTTP %d (attempt %d)", provider, response.status_code, attempt)
        if attempt <= retries:
            time.sleep(0.5 * 2 ** (attempt - 1))
    raise ProviderUnavailableError(f"{provider} is unavailable")


def _protein_name(item: dict) -> str | None:
    desc = item.get("proteinDescription") or {}
    for key in ("recommendedName", "submissionNames"):
        value = desc.get(key)
        if isinstance(value, list):
            value = value[0] if value else None
        if value and value.get("fullName", {}).get("value"):
            return value["fullName"]["value"]
    return None


def _gene(item: dict) -> str | None:
    genes = item.get("genes") or []
    return (genes[0].get("geneName") or {}).get("value") if genes else None


class UniProtClient:
    def __init__(self, client: httpx.Client | None = None, retries: int = 2) -> None:
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=httpx.Timeout(10.0))
        self.retries = retries

    def close(self) -> None:
        self._client.close()

    def search(self, name: str, organism: str | None, limit: int = 10) -> list[ProteinCandidate]:
        """Reviewed entries matching a gene or protein name, optionally within an organism."""
        text = _UNSAFE.sub(" ", name).strip()
        if not text:
            return []
        query = f'(gene:"{text}" OR protein_name:"{text}") AND (reviewed:true)'
        if organism:
            org = _UNSAFE.sub(" ", organism).strip()
            query += (
                f" AND (organism_id:{org})" if org.isdigit() else f' AND (organism_name:"{org}")'
            )
        response = request_json(
            self._client,
            "/uniprotkb/search",
            {"query": query, "fields": _SEARCH_FIELDS, "format": "json", "size": limit},
            self.retries,
            "UniProt",
        )
        if response.status_code == 400:
            return []
        if response.status_code != 200:
            raise ProviderUnavailableError(f"UniProt search returned HTTP {response.status_code}")
        try:
            results = response.json().get("results", [])
        except ValueError as exc:
            raise ProviderUnavailableError("UniProt returned malformed JSON") from exc
        return [
            ProteinCandidate(
                accession=item["primaryAccession"],
                entry_name=item.get("uniProtkbId"),
                protein_name=_protein_name(item),
                gene=_gene(item),
                organism=(item.get("organism") or {}).get("scientificName"),
                taxon_id=(item.get("organism") or {}).get("taxonId"),
                length=(item.get("sequence") or {}).get("length"),
                reviewed="reviewed" in str(item.get("entryType", "")).lower()
                and "unreviewed" not in str(item.get("entryType", "")).lower(),
            )
            for item in results
            if item.get("primaryAccession")
        ][:limit]

    def entry(self, accession: str) -> UniProtEntry | None:
        """Current entry for a canonical accession; ``None`` if absent or inactive."""
        response = request_json(
            self._client, f"/uniprotkb/{accession}", {"format": "json"}, self.retries, "UniProt"
        )
        if response.status_code in {400, 404, 410}:
            return None
        if response.status_code != 200:
            raise ProviderUnavailableError(f"UniProt entry returned HTTP {response.status_code}")
        try:
            item = response.json()
            entry_type = str(item.get("entryType", ""))
            if entry_type.lower().startswith("inactive") or "sequence" not in item:
                return None
            return UniProtEntry(
                accession=item["primaryAccession"],
                entry_name=item.get("uniProtkbId"),
                protein_name=_protein_name(item),
                gene=_gene(item),
                organism=(item.get("organism") or {}).get("scientificName"),
                taxon_id=(item.get("organism") or {}).get("taxonId"),
                reviewed="unreviewed" not in entry_type.lower(),
                sequence=normalize_sequence(item["sequence"]["value"]),
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderUnavailableError("UniProt returned an unusable entry") from exc
