"""Verify the Modal MCP endpoint using one prediction on a reference accession."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from protloom.mcp.server import UI_URI
from protloom.mlp import MLP_WEIGHT, MODEL_NAME

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "protloom-deployment-smoke", "version": "1"},
    },
}


async def verify(endpoint: str, token: str | None, accession: str, snapshot: str) -> dict:
    start = time.perf_counter()
    parsed = urlsplit(endpoint)
    if (
        parsed.scheme != "https"
        or parsed.hostname is None
        or not parsed.hostname.endswith(".modal.run")
        or parsed.path != "/mcp"
        or parsed.username
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Expected an HTTPS modal.run URL ending in /mcp")
    if token is not None:
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as anonymous:
            denial = await anonymous.post(
                endpoint, json=INIT, headers={"Accept": "application/json, text/event-stream"}
            )
        if denial.status_code not in {401, 403}:
            raise RuntimeError(f"Expected access denial, received HTTP {denial.status_code}")

    async with Client(StreamableHttpTransport(endpoint, auth=token), timeout=360) as client:
        names = {tool.name for tool in await client.list_tools()}
        if (
            not {"search_proteins", "analyze_protein", "predict_functions", "compare_predictions"}
            <= names
        ):
            raise RuntimeError("Expected tools are missing")
        if not await client.read_resource(UI_URI):
            raise RuntimeError("MCP analysis interface is missing")
        result = await client.call_tool(
            "predict_functions", {"accession": accession, "aspects": ["MF", "BP", "CC"], "limit": 5}
        )
        payload = result.structured_content or {}
        versions = payload.get("versions") or {}
        if payload.get("status") != "ok" or versions.get("snapshot_id") != snapshot:
            raise RuntimeError(
                f"Prediction unavailable on the expected snapshot ({payload.get('status')})"
            )
        if versions.get("model") != MODEL_NAME or not versions.get("model_bundle"):
            raise RuntimeError("Missing model identity")
        heads = {a["aspect"]: a["mlp_head"] for a in payload["predictions"]}
        if (
            set(heads) != {"MF", "BP", "CC"}
            or versions.get("selection_policy") != "aspect_aware_reranking"
        ):
            raise RuntimeError("Incomplete model routing")
        for group in payload["predictions"]:
            neural = bool(group["mlp_head"])
            if neural and not any(t.get("mlp_score") is not None for t in group["predictions"]):
                raise RuntimeError("Expected neural predictions")
            for term in group["predictions"]:
                parts = [term.get(k) for k in ("neighbor_score", "annotation_score")]
                active = [v for v in parts if v is not None]
                if not active or not term["evidence"]["neighbors"]:
                    raise RuntimeError("Missing transfer evidence")
                transfer = term["transfer_score"]
                if abs(transfer - sum(active) / len(active)) > 1.1e-6:
                    raise RuntimeError("Invalid transfer support")
                score = transfer
                if neural:
                    score = (1 - MLP_WEIGHT) * transfer + MLP_WEIGHT * (term["mlp_score"] or 0)
                elif (
                    term.get("mlp_score") is not None
                    or not payload["annotation_counts"][group["aspect"]]["experimental"]
                ):
                    raise RuntimeError("Unexpected transfer-only ranking")
                if abs(term["score"] - score) > 1.1e-6:
                    raise RuntimeError("Production score does not match its components")
    access = "anonymous" if token is None else "authenticated"
    print(f"Verified {access} MCP access, UI and aspect routing on {snapshot}.")
    return {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "access": access,
        "accession": accession,
        "versions": versions,
        "mlp_heads": heads,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "timing_ms": payload.get("timing_ms", {}),
        "ranked_terms": [
            {
                k: term[k]
                for k in ("aspect", "go_id", "score", "mlp_score", "transfer_score", "propagated")
            }
            for aspect in payload["predictions"]
            for term in aspect["predictions"]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--token-file", type=Path, default=Path("data/cloud/access-token.txt"))
    parser.add_argument("--public", action="store_true", help="Use the endpoint without a token.")
    parser.add_argument("--accession", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--report", type=Path, help="Save timings and ranked GO terms as JSON.")
    args = parser.parse_args()
    token = None if args.public else args.token_file.read_text(encoding="utf-8-sig").strip()
    report = asyncio.run(verify(args.endpoint, token, args.accession, args.snapshot))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
