"""QuickGO annotation client for the current annotations of a public accession."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from protloom.providers.uniprot import ProviderUnavailableError, request_json

BASE_URL = "https://www.ebi.ac.uk/QuickGO/services"
PAGE_SIZE = 200
MAX_PAGES = 25  # 5,000 annotations; larger sets are reported as incomplete


class IncompleteAnnotationsError(ProviderUnavailableError):
    """More annotations exist than the bounded fetch retrieved."""


@dataclass(frozen=True)
class LiveAnnotation:
    go_id: str
    go_name: str | None
    aspect: str | None
    evidence_code: str
    relation: str
    negated: bool
    reference: str | None
    assigned_by: str | None
    date: str | None
    gene_product: str


class QuickGOClient:
    def __init__(self, client: httpx.Client | None = None, retries: int = 2) -> None:
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=httpx.Timeout(15.0))
        self.retries = retries

    def close(self) -> None:
        self._client.close()

    def annotations(self, accession: str) -> list[LiveAnnotation]:
        """All annotations for ``UniProtKB:<accession>`` across bounded pages."""
        out: list[LiveAnnotation] = []
        page, total = 1, 1
        while page <= total:
            if page > MAX_PAGES:
                raise IncompleteAnnotationsError("Annotation set exceeds the bounded fetch size")
            response = request_json(
                self._client,
                "/annotation/search",
                {
                    "geneProductId": f"UniProtKB:{accession}",
                    "limit": PAGE_SIZE,
                    "page": page,
                    "includeFields": "goName",
                },
                self.retries,
                "QuickGO",
            )
            if response.status_code != 200:
                raise ProviderUnavailableError(f"QuickGO returned HTTP {response.status_code}")
            try:
                body = response.json()
                total = int((body.get("pageInfo") or {}).get("total", 1) or 1)
                for item in body.get("results", []):
                    qualifier = str(item.get("qualifier") or "")
                    parts = qualifier.split("|")
                    out.append(
                        LiveAnnotation(
                            go_id=item["goId"],
                            go_name=item.get("goName"),
                            aspect=item.get("goAspect"),
                            evidence_code=item.get("goEvidence") or "",
                            relation=next((p for p in parts if p and p != "NOT"), ""),
                            negated="NOT" in parts,
                            reference=item.get("reference"),
                            assigned_by=item.get("assignedBy"),
                            date=item.get("date"),
                            gene_product=item.get("geneProductId") or "",
                        )
                    )
            except (KeyError, ValueError, TypeError) as exc:
                raise ProviderUnavailableError("QuickGO returned an unusable response") from exc
            page += 1
        return out
