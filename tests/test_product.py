import asyncio
import json
import logging
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from protloom.config import Environment, MethodConfig, RuntimeSettings
from protloom.data.snapshots import SnapshotRegistry
from protloom.inference import PredictionResponse, run_prediction
from protloom.mcp.server import create_app, create_server
from protloom.ontology import Aspect, EvidenceGroup
from protloom.providers.quickgo import QuickGOClient
from protloom.providers.uniprot import ProviderUnavailableError, UniProtClient
from protloom.results import MAX_DISPLAYED_ANNOTATIONS, align_changes, summarize_annotations
from protloom.schemas import AnalysisResult, Annotation, AnnotationOrigin, ProteinQuery, Status
from protloom.service import ProtLoomService

TOKEN = "t" * 40


def _uniprot_payload(acc="X0S030", seq="MKVLAAGG" * 4):
    return {
        "primaryAccession": acc,
        "uniProtkbId": "SYN30_FIXTR",
        "entryType": "UniProtKB reviewed (Swiss-Prot)",
        "proteinDescription": {"recommendedName": {"fullName": {"value": "Live protein"}}},
        "organism": {"scientificName": "Synthetic fixture organism", "taxonId": 0},
        "genes": [{"geneName": {"value": "syn30"}}],
        "sequence": {"value": seq, "length": len(seq)},
    }


def uniprot(handler) -> UniProtClient:
    return UniProtClient(
        httpx.Client(base_url="https://rest.uniprot.org", transport=httpx.MockTransport(handler)),
        retries=1,
    )


def quickgo(handler) -> QuickGOClient:
    return QuickGOClient(
        httpx.Client(
            base_url="https://www.ebi.ac.uk/QuickGO/services",
            transport=httpx.MockTransport(handler),
        ),
        retries=1,
    )


def down(_request):
    return httpx.Response(503)


# ------------------------------------------------------------------ providers


def test_uniprot_entry_parsing_missing_and_unavailable():
    client = uniprot(lambda r: httpx.Response(200, json=_uniprot_payload()))
    entry = client.entry("X0S030")
    assert entry.protein_name == "Live protein" and entry.gene == "syn30"
    assert uniprot(lambda r: httpx.Response(404)).entry("P00000") is None
    inactive = {**_uniprot_payload(), "entryType": "Inactive"}
    assert uniprot(lambda r: httpx.Response(200, json=inactive)).entry("X0S030") is None
    with pytest.raises(ProviderUnavailableError):
        uniprot(down).entry("X0S030")


def test_uniprot_search_sanitizes_and_parses():
    seen = {}

    def handler(request):
        seen["query"] = request.url.params["query"]
        return httpx.Response(200, json={"results": [_uniprot_payload()]})

    results = uniprot(handler).search('hemo"globin; DROP', "9606", 5)
    assert results[0].accession == "X0S030" and results[0].reviewed
    assert '"hemo globin  DROP"' in seen["query"] and "organism_id:9606" in seen["query"]


def test_quickgo_paginates_and_parses_not():
    def handler(request):
        page = int(request.url.params["page"])
        item = {
            "goId": f"GO:000000{page}",
            "goName": "x",
            "goAspect": "molecular_function",
            "goEvidence": "IDA",
            "qualifier": "NOT|enables" if page == 2 else "enables",
            "reference": "PMID:1",
            "assignedBy": "UniProt",
            "date": "20200101",
            "geneProductId": "UniProtKB:X0S030",
        }
        return httpx.Response(200, json={"results": [item], "pageInfo": {"total": 2}})

    annotations = quickgo(handler).annotations("X0S030")
    assert [a.go_id for a in annotations] == ["GO:0000001", "GO:0000002"]
    assert annotations[1].negated and annotations[1].relation == "enables"
    with pytest.raises(ProviderUnavailableError):
        quickgo(down).annotations("X0S030")


# ------------------------------------------------------------------ service


def make_service(
    reference_root,
    *,
    enabled=True,
    live=False,
    up=None,
    qg=None,
    backend=None,
    env=Environment.LOCAL,
    rpm=60,
    generative=False,
):
    settings = RuntimeSettings(
        environment=env,
        reference_root=reference_root,
        live_providers=live,
        prediction_enabled=enabled,
        requests_per_minute=rpm,
        generative_enrichment=generative,
    )
    method = MethodConfig()
    registry = SnapshotRegistry(reference_root)
    if backend is None:

        def backend(request):
            return run_prediction(request, registry, method)

    return ProtLoomService(settings, method, registry, backend, uniprot=up, quickgo=qg)


def test_live_annotations_fall_back_to_snapshot_with_stale_warning(reference_root):
    service = make_service(
        reference_root,
        live=True,
        up=uniprot(lambda r: httpx.Response(200, json=_uniprot_payload())),
        qg=quickgo(down),
    )
    result = service.analyze(ProteinQuery(accession="X0S030"))
    assert result.status == Status.OK
    assert result.protein.source == "live"
    assert result.annotation_source == "snapshot" and result.known_annotations
    assert any("stale" in w for w in result.warnings)


def test_unavailable_is_not_reported_as_empty(reference_root):
    service = make_service(
        reference_root,
        live=True,
        up=uniprot(lambda r: httpx.Response(200, json=_uniprot_payload(acc="Q9ZZZ9"))),
        qg=quickgo(down),
    )
    result = service.analyze(ProteinQuery(accession="Q9ZZZ9"))
    assert result.annotation_source == "unavailable"
    assert any("does not mean it has no annotations" in w for w in result.warnings)


def test_assumption_validation(reference_root):
    service = make_service(reference_root)
    leaf = "GO:9900040"  # replacement target of obsolete GO:9990001 in the fixture
    result = service.analyze(
        ProteinQuery(
            accession="X0S030",
            assumptions=["GO:9990001", "GO:9990002", "GO:0003674", "GO:7777777", leaf],
        )
    )
    assert [a.go_id for a in result.assumptions] == [leaf]  # mapped and deduplicated
    rejected = " ".join(result.rejected_assumptions)
    assert "GO:9990002" in rejected and "GO:0003674" in rejected and "GO:7777777" in rejected
    assert any("mapped" in w for w in result.warnings)


def test_disabled_gate_never_invokes_backend(reference_root):
    calls = []
    service = make_service(
        reference_root, enabled=False, backend=lambda r: calls.append(r) or pytest.fail("called")
    )
    result = service.predict(ProteinQuery(accession="X0S030"))
    assert result.status == Status.CAPACITY_EXHAUSTED and not calls


def test_rate_limit_is_enforced_before_backend(reference_root):
    service = make_service(reference_root, rpm=1)
    assert service.predict(ProteinQuery(accession="X0S030", aspects=["MF"])).status == Status.OK
    second = service.predict(ProteinQuery(accession="X0S030", aspects=["MF"]))
    assert second.status == Status.CAPACITY_EXHAUSTED


def test_production_refuses_synthetic_snapshot(reference_root):
    service = make_service(reference_root, env=Environment.PRODUCTION)
    assert service.analyze(ProteinQuery(accession="X0S030")).status == Status.NOT_READY


def test_prediction_reuses_snapshot_embedding_and_rejects_unvalidated_encoding(
    reference_root, caplog
):
    service = make_service(reference_root)
    caplog.set_level(logging.DEBUG)
    result = service.predict(ProteinQuery(accession="X0S030", limit=5))
    assert result.status == Status.OK
    assert all(len(a.predictions) <= 5 for a in result.predictions)
    assert result.versions.method_fingerprint == MethodConfig().transfer_fingerprint()
    assert result.versions.model == "ProtLoom:label-transfer"
    assert all(a.context is None for a in result.predictions)
    assert all(r.tabicl_score is None for a in result.predictions for r in a.predictions)
    novel = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQ"
    seq_result = service.predict(ProteinQuery(sequence=novel))
    assert seq_result.status == Status.UNSUPPORTED_SEQUENCE
    assert novel not in caplog.text  # raw sequences are never logged


def test_comparison_uses_same_snapshot_and_aligns_terms(reference_root):
    service = make_service(reference_root)
    base = service.predict(ProteinQuery(accession="X0S030", aspects=["BP"], limit=50))
    top = base.predictions[0].predictions[0].go_id
    comparison = service.compare(ProteinQuery(accession="X0S030", aspects=["BP"], limit=50), [top])
    assert comparison.status == Status.OK and comparison.comparable
    assert comparison.before.versions.snapshot_id == comparison.after.versions.snapshot_id
    kinds = {c.go_id: c.change for c in comparison.changes}
    assert kinds[top] == "now_known"
    assert align_changes(base, base) and all(
        c.change == "unchanged" for c in align_changes(base, base)
    )


def test_comparison_validates_before_spending_and_reuses_noop(reference_root):
    calls = []

    def backend(request):
        calls.append(request.timeout_s)
        return PredictionResponse(status=Status.OK)

    service = make_service(reference_root, backend=backend)
    query = ProteinQuery(accession="X0S030")
    too_many = [f"GO:{i:07d}" for i in range(1, 27)]
    assert service.compare(query, too_many).status == Status.INVALID_INPUT
    assert calls == []
    comparison = service.compare(query, ["GO:9999998"])
    assert comparison.status == Status.OK and comparison.comparable
    assert comparison.after.rejected_assumptions and comparison.added_assumptions == []
    assert len(calls) == 1 and 0 < calls[0] <= service.settings.request_timeout_s


def test_trimming_preserves_aspect_coverage_and_counts():
    records = [
        Annotation(
            go_id=f"GO:{i:07d}",
            name="fixture",
            aspect=aspect,
            origin=AnnotationOrigin.ASSERTED,
            evidence_group=EvidenceGroup.EXPERIMENTAL,
            source="snapshot",
            used_as_knowledge=False,
        )
        for aspect, n in ((Aspect.BP, 350), (Aspect.CC, 20), (Aspect.MF, 40))
        for i in range(1, n + 1)
    ]
    result = summarize_annotations(AnalysisResult(status=Status.OK, known_annotations=records))
    assert len(result.known_annotations) == MAX_DISPLAYED_ANNOTATIONS
    assert {a.aspect for a in result.known_annotations} == set(Aspect)
    assert result.annotation_counts[Aspect.BP].total == 350
    assert result.annotation_counts[Aspect.MF].experimental == 40
    assert summarize_annotations(result).annotation_counts[Aspect.BP].total == 350


def test_worker_failure_does_not_disclose_payload_or_keep_gate(reference_root, caplog):
    error = iter((TimeoutError("internal payload"), RuntimeError("internal payload")))

    def backend(_request):
        raise next(error)

    service = make_service(reference_root, backend=backend)
    query = ProteinQuery(accession="X0S030")
    assert service.predict(query).status == Status.TIMEOUT
    result = service.predict(query)
    assert result.status == Status.MODEL_UNAVAILABLE
    assert "internal payload" not in caplog.text + result.message


# ------------------------------------------------------------------ MCP


def test_mcp_tools_resource_and_structured_results(reference_root):
    settings = RuntimeSettings(reference_root=reference_root, live_providers=False)
    mcp = create_server(make_service(reference_root), settings)

    async def scenario():
        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            assert set(tools) == {
                "search_proteins",
                "analyze_protein",
                "predict_functions",
                "compare_predictions",
            }
            assert (
                tools["predict_functions"].meta["ui"]["resourceUri"]
                == "ui://protloom/analysis.html"
            )
            assert tools["search_proteins"].annotations.read_only_hint
            resource = (await client.read_resource("ui://protloom/analysis.html"))[0]
            assert resource.mime_type == "text/html;profile=mcp-app"
            result = await client.call_tool(
                "predict_functions", {"accession": "X0S030", "aspects": ["MF"]}
            )
            payload = result.structured_content
            assert payload["status"] == "ok" and payload["schema_version"] == "1.1"
            assert payload["known_annotations"]
            assert payload["predictions"][0]["predictions"]
            text = result.content[0].text
            assert "Known annotations" in text and "model scores" in text and "DEMO DATA" in text
            bad = await client.call_tool(
                "analyze_protein", {"accession": "nope"}, raise_on_error=False
            )
            assert bad.structured_content["status"] == "invalid_input"
            assert "Traceback" not in bad.content[0].text
            found = await client.call_tool("search_proteins", {"name": "syn3"})
            assert found.structured_content["candidates"]

    asyncio.run(scenario())


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("public", [False, True])
def test_streamable_http_access(reference_root, public):
    settings = RuntimeSettings(
        reference_root=reference_root,
        live_providers=False,
        access_token=TOKEN,
        public_serving=public,
    )
    app = create_app(settings)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        base = f"http://127.0.0.1:{port}"
        assert httpx.get(f"{base}/healthz").json() == {"status": "ok"}
        assert httpx.get(f"{base}/readyz").json()["snapshot_ready"] is True
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        }
        denied = httpx.post(
            f"{base}/mcp", json=init, headers={"Accept": "application/json, text/event-stream"}
        )
        assert denied.status_code == (200 if public else 401)
        if public:
            oversized = httpx.post(f"{base}/mcp", content=b"x" * (16 * 1024 + 1))
            assert oversized.status_code == 413
            assert "ProtLoom" in httpx.get(f"{base}/guide").text
            assert "Privacy notice" in httpx.get(f"{base}/privacy").text
            assert httpx.get(f"{base}/icon.png").headers["content-type"] == "image/png"

        async def scenario():
            transport = StreamableHttpTransport(f"{base}/mcp", auth=None if public else TOKEN)
            async with Client(transport) as client:
                tools = await client.list_tools()
                assert len(tools) == 4
                assert all(
                    tool.title and tool.annotations and tool.annotations.read_only_hint
                    for tool in tools
                )
                result = await client.call_tool("analyze_protein", {"accession": "X0S030"})
                assert result.structured_content["protein"]["accession"] == "X0S030"
                assert json.dumps(result.structured_content)

        asyncio.run(scenario())
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_public_prediction_requires_quota_and_rejects_raw_sequence(reference_root):
    settings = RuntimeSettings(
        reference_root=reference_root, public_serving=True, prediction_enabled=True
    )
    with pytest.raises(RuntimeError, match="shared quota"):
        create_app(settings)

    calls = []
    slots = iter([True, False])

    def backend(request):
        calls.append(request)
        return PredictionResponse(status=Status.OK)

    service = ProtLoomService(
        settings,
        MethodConfig(),
        SnapshotRegistry(reference_root),
        backend,
        reserve_prediction=lambda: next(slots),
    )
    assert service.predict(ProteinQuery(sequence="MKVLAAGG")).status == Status.UNSUPPORTED_SEQUENCE
    assert service.predict(ProteinQuery(accession="X0S030")).status == Status.OK
    assert calls[0].reference_embedding_only
    assert service.predict(ProteinQuery(accession="X0S030")).status == Status.CAPACITY_EXHAUSTED
    assert service.predict(ProteinQuery(accession="X0S030")).status == Status.CAPACITY_EXHAUSTED
    assert len(calls) == 1


# ------------------------------------------------------------------ optional evidence mode


def test_enrichment_request_without_capability_returns_standard_once(reference_root):
    calls = []
    registry = SnapshotRegistry(reference_root)

    def backend(request):
        calls.append(request)
        return run_prediction(request, registry, MethodConfig())

    service = make_service(reference_root, backend=backend)
    result = service.predict(
        ProteinQuery(accession="X0S030", aspects=["MF"], generative_enrichment=True)
    )
    assert len(calls) == 1 and calls[0].generative_allowed is False  # no extra work
    ev = result.evidence
    assert (ev.requested_mode, ev.effective_mode, ev.generative_capability) == (
        "generative_enrichment",
        "standard",
        False,
    )
    gen = {c.source.value: c for c in ev.channels}["generative"]
    assert gen.status.value == "disabled"
    assert any("not applied" in w for w in result.warnings)


def test_enrichment_with_capability_but_no_artifact_is_unavailable(reference_root):
    service = make_service(reference_root, generative=True)
    result = service.predict(
        ProteinQuery(accession="X0S030", aspects=["MF"], generative_enrichment=True)
    )
    assert result.status == Status.OK and result.evidence.generative_capability
    gen = {c.source.value: c for c in result.evidence.channels}["generative"]
    assert gen.status.value == "unavailable" and result.evidence.effective_mode == "standard"
    assert result.predictions[0].predictions  # meaningful standard fallback


def test_budget_blocked_enrichment_never_reaches_worker(reference_root):
    service = make_service(
        reference_root, enabled=False, backend=lambda r: pytest.fail("worker invoked")
    )
    result = service.predict(ProteinQuery(accession="X0S030", generative_enrichment=True))
    assert result.status == Status.CAPACITY_EXHAUSTED
    assert result.evidence.channels[0].status.value == "budget_blocked"


def test_comparison_keeps_the_requested_mode(reference_root):
    calls = []
    registry = SnapshotRegistry(reference_root)

    def backend(request):
        calls.append(request.generative_enrichment)
        return run_prediction(request, registry, MethodConfig())

    service = make_service(reference_root, backend=backend)
    base = service.predict(ProteinQuery(accession="X0S030", aspects=["BP"]))
    term = base.predictions[0].predictions[0].go_id
    calls.clear()
    comparison = service.compare(
        ProteinQuery(accession="X0S030", aspects=["BP"], generative_enrichment=True), [term]
    )
    assert calls == [True, True] and comparison.comparable


def test_mcp_exposes_single_optional_setting(reference_root):
    settings = RuntimeSettings(reference_root=reference_root, live_providers=False)
    mcp = create_server(make_service(reference_root), settings)

    async def scenario():
        async with Client(mcp) as client:
            tools = {t.name: t for t in await client.list_tools()}
            for name in ("predict_functions", "compare_predictions"):
                prop = tools[name].input_schema["properties"]["generative_enrichment"]
                assert prop["type"] == "boolean" and prop["default"] is False
            for name in ("search_proteins", "analyze_protein"):
                assert "generative_enrichment" not in tools[name].input_schema["properties"]
            result = await client.call_tool(
                "predict_functions",
                {"accession": "X0S030", "aspects": ["MF"], "generative_enrichment": True},
            )
            text = result.content[0].text
            assert "Mode: standard (requested generative_enrichment; not applied)" in text
            evidence = result.structured_content["evidence"]
            assert evidence["requested_mode"] == "generative_enrichment"

    asyncio.run(scenario())
