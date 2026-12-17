import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import analysisFixture from "./fixtures/analysis.demo.json";
import comparisonFixture from "./fixtures/comparison.demo.json";
import { ASPECT_NAMES, parsePayload, type Analysis, type Comparison } from "../src/schema";
import { analysisMetadata, analysisToTsv, exportFilename } from "../src/exportTable";
import { View } from "../src/View";

afterEach(cleanup);

function analysis(): Analysis {
  const parsed = parsePayload(structuredClone(analysisFixture));
  if (parsed.kind !== "analysis") throw new Error("fixture invalid");
  return parsed.data;
}

function comparison(): Comparison {
  const parsed = parsePayload(structuredClone(comparisonFixture));
  if (parsed.kind !== "comparison") throw new Error("fixture invalid");
  return parsed.data;
}

function renderView(overrides: Partial<Parameters<typeof View>[0]> = {}) {
  const props = {
    analysis: analysis(), comparison: null, comparing: false, compareError: null,
    onCompare: vi.fn(), onExport: vi.fn(), exportNote: null, ...overrides,
  };
  render(<View {...props} />);
  return props;
}

describe("contract validation", () => {
  it("accepts server fixtures and rejects untrusted payloads", () => {
    expect(parsePayload(analysisFixture).kind).toBe("analysis");
    expect(parsePayload(comparisonFixture).kind).toBe("comparison");
    expect(parsePayload({ ...analysisFixture, schema_version: "0.9" }).kind).toBe("invalid");
    expect(parsePayload({ ...analysisFixture, kind: "Other" }).kind).toBe("invalid");
    const tampered = structuredClone(analysisFixture) as any;
    tampered.predictions[0].predictions[0].score = 2;
    expect(parsePayload(tampered).kind).toBe("invalid");
    expect(parsePayload(null).kind).toBe("invalid");
  });
});

describe("analysis view", () => {
  it("shows identity, demo marking and known annotations separately", () => {
    renderView();
    expect(screen.getByRole("heading", { level: 1 }).textContent).toContain("X0S030");
    expect(screen.getByRole("note").textContent).toMatch(/synthetic fixture/i);
    expect(screen.getByText(/experimental\)/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /show evidence/i }));
    expect(screen.getByRole("table", { name: /known annotations/i })).toBeTruthy();
  });

  it("distinguishes unavailable evidence from zero annotations", () => {
    renderView({ analysis: { ...analysis(), annotation_source: "unavailable", known_annotations: [] } });
    expect(screen.getByText(/counts are unknown/i)).toBeTruthy();
    expect(screen.queryByText(/MF 0/)).toBeNull();
  });

  it("exports evidence independently of whether the model used it", () => {
    const data = analysis();
    const record = { ...data.known_annotations[0], negated: false };
    data.known_annotations = [
      { ...record, evidence_group: "curated", evidence_code: "TAS", used_as_knowledge: true },
      { ...record, evidence_group: "experimental", evidence_code: "IDA", used_as_knowledge: false },
    ];
    const rows = analysisToTsv(data).split("\n");
    expect(rows[1]).toContain("known_TAS");
    expect(rows[2]).toContain("known_experimental");
  });

  it("uses complete annotation totals when the evidence list is capped", () => {
    const data = analysis();
    data.annotation_counts = {
      MF: { total: 37, experimental: 24 },
      BP: { total: 600, experimental: 300 },
      CC: { total: 12, experimental: 7 },
    };
    renderView({ analysis: data });
    expect(screen.getByText(/MF 37 \(24 experimental\).*BP 600.*CC 12/)).toBeTruthy();
  });

  it("switches aspects, filters, sorts and expands evidence without host calls", () => {
    const props = renderView();
    const tabs = screen.getAllByRole("tab");
    expect(tabs.map((t) => t.textContent)).toEqual(Object.values(ASPECT_NAMES));
    expect(screen.getByRole("heading", { name: /what might this protein do/i })).toBeTruthy();
    fireEvent.click(tabs[1]);
    expect(tabs[1].getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("heading", { name: /which processes/i })).toBeTruthy();
    fireEvent.click(screen.getByText(/all ranked terms and evidence/i));
    const table = screen.getByRole("table", { name: /predicted go terms for BP/i });
    const first = within(table).getAllByRole("row")[1];
    const termButton = within(first).getByRole("button");
    fireEvent.click(termButton);
    expect(termButton.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText(/Candidate sources/)).toBeTruthy();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "no-such-term" } });
    expect(screen.getByText(/No terms match/)).toBeTruthy();
    fireEvent.change(screen.getByRole("searchbox"), { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Score" }));
    const scores = within(table).getAllByRole("row").slice(1).map((r) => r as HTMLTableRowElement).filter((r) => r.cells.length === 4)
      .map((r) => Number(r.cells[3].textContent!.replace("*", "")));
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(props.onCompare).not.toHaveBeenCalled();
  });

  it("validates assumption input and triggers an explicit recompute", () => {
    const props = renderView();
    fireEvent.click(screen.getByText(/compare with an added hypothesis/i));
    const input = screen.getByLabelText(/assume additional go terms/i);
    fireEvent.change(input, { target: { value: "GO:123" } });
    expect(screen.getByText(/Not GO identifiers/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Recompute" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(input, { target: { value: "go:9910003, GO:9910013" } });
    fireEvent.click(screen.getByRole("button", { name: "Recompute" }));
    expect(props.onCompare).toHaveBeenCalledWith(["GO:9910003", "GO:9910013"], false);
  });

  it("renders aligned comparison changes", () => {
    renderView({ comparison: comparison() });
    const table = screen.getByRole("table", { name: /changes after adding assumptions/i });
    expect(within(table).getByText("now known")).toBeTruthy();
    expect(screen.getByText(/Same snapshot and settings/)).toBeTruthy();
  });

  it("shows error and insufficient-context states honestly", () => {
    const failed: Analysis = { ...analysis(), status: "capacity_exhausted", message: "Prediction is disabled.", predictions: [] };
    renderView({ analysis: failed });
    expect(screen.getByRole("alert").textContent).toMatch(/capacity/i);
    expect(screen.queryByRole("tablist")).toBeNull();
    cleanup();
    const sparse = analysis();
    sparse.predictions = [{ aspect: "MF", outcome: "insufficient_context", predictions: [], message: "Context has 2 positive rows." }];
    renderView({ analysis: sparse });
    expect(screen.getByText(/Context has 2 positive rows/)).toBeTruthy();
  });

  it("explains single-category location predictions before showing scores and codes", () => {
    const data = analysis();
    data.predictions = data.predictions.filter((group) => group.aspect === "CC");
    renderView({ analysis: data });
    expect(screen.getByRole("heading", { name: /where might this protein be found/i })).toBeTruthy();
    expect(screen.queryByRole("tablist")).toBeNull();
    const details = screen.getByText(/all ranked terms and evidence/i).closest("details");
    expect(details?.open).toBe(false);
  });

  it("exports the displayed analysis as TSV with provenance and snapshot", () => {
    const props = renderView();
    fireEvent.click(screen.getByRole("button", { name: /export tsv/i }));
    expect(props.onExport).toHaveBeenCalled();
    const tsv = analysisToTsv(analysis()).trim().split("\n");
    expect(tsv[0]).toBe("go_id\tname\taspect\tscore\tprovenance\tsnapshot_id");
    expect(tsv.some((l) => l.includes("\tpredicted\t") || l.includes("predicted_propagated"))).toBe(true);
    expect(tsv.some((l) => l.includes("known_experimental"))).toBe(true);
    expect(tsv.every((l) => l.split("\t").length === 6)).toBe(true);
    expect(exportFilename(analysis())).toBe("protloom-X0S030-synthetic-fixture.tsv");
  });
});

describe("optional generative enrichment", () => {
  it("shows the toggle only when the deployment enables it and never runs on toggle alone", () => {
    const props = renderView();
    fireEvent.click(screen.getByText(/compare with an added hypothesis/i));
    const toggle = screen.getByRole("checkbox", { name: /generative enrichment/i });
    fireEvent.click(toggle);
    expect(props.onCompare).not.toHaveBeenCalled();
    expect(screen.getByText(/Applies to the next recompute/)).toBeTruthy();
    fireEvent.change(screen.getByLabelText(/assume additional go terms/i), { target: { value: "GO:9910003" } });
    fireEvent.click(screen.getByRole("button", { name: "Recompute" }));
    expect(props.onCompare).toHaveBeenCalledWith(["GO:9910003"], true);
    cleanup();
    const noCapability = analysis();
    noCapability.evidence = { ...noCapability.evidence, generative_capability: false };
    renderView({ analysis: noCapability });
    fireEvent.click(screen.getByText(/compare with an added hypothesis/i));
    expect(screen.queryByRole("checkbox", { name: /generative enrichment/i })).toBeNull();
  });

  it("reports requested vs effective mode honestly", () => {
    renderView();
    expect(screen.getByText(/Generative enrichment applied/)).toBeTruthy();
    cleanup();
    const degraded = analysis();
    degraded.evidence = {
      ...degraded.evidence,
      effective_mode: "standard",
      channels: [{ source: "generative", status: "unavailable", candidates: 0, reason: "No validated generative evidence artifact" }],
    };
    renderView({ analysis: degraded });
    expect(screen.getByText(/requested but not applied; standard analysis shown \(No validated/)).toBeTruthy();
  });

  it("labels experimental evidence inside term details and exports mode metadata", () => {
    const data = analysis();
    const group = data.predictions.find((g) => g.predictions.some((p) => p.evidence.additional.length))!;
    renderView({ analysis: data });
    fireEvent.click(screen.getByRole("tab", { name: ASPECT_NAMES[group.aspect] }));
    fireEvent.click(screen.getByText(/all ranked terms and evidence/i));
    const target = group.predictions.find((p) => p.evidence.additional.length)!;
    fireEvent.click(screen.getByRole("button", { name: target.name }));
    expect(screen.getByText("Experimental evidence")).toBeTruthy();
    const meta = JSON.parse(analysisMetadata(data));
    expect(meta.evidence.effective_mode).toBe("generative_enrichment");
    expect(meta.versions.snapshot_id).toBe("synthetic-fixture");
  });
});
