import { useState } from "react";
import { useApp, useHostStyles } from "@modelcontextprotocol/ext-apps/react";
import type { App as McpApp } from "@modelcontextprotocol/ext-apps";
import { parsePayload, type Analysis, type Comparison, type Payload } from "./schema";
import { analysisMetadata, analysisToTsv, exportFilename } from "./exportTable";
import { View } from "./View";

type Result = { analysis: Analysis; comparison: Comparison | null };

function unpack(payload: Payload): Result | string {
  if (payload.kind === "invalid") return payload.error;
  if (payload.kind === "analysis") return { analysis: payload.data, comparison: null };
  const analysis = payload.data.before ?? payload.data.after;
  if (!analysis) return payload.data.message ?? "Comparison unavailable.";
  return { analysis, comparison: payload.data };
}

export function App() {
  const [args, setArgs] = useState<Record<string, unknown>>({});
  const [result, setResult] = useState<Result | string | null>(null);
  const [revision, setRevision] = useState(0);

  const { app, error } = useApp({
    appInfo: { name: "ProtLoom", version: "0.1.0" },
    capabilities: {},
    onAppCreated: (created: McpApp) => {
      created.ontoolinput = (params) => {
        setArgs(params.arguments ?? {});
        setResult(null);
      };
      created.ontoolresult = (response) => {
        setResult(unpack(parsePayload(response.structuredContent)));
        setRevision((n) => n + 1);
      };
      created.ontoolcancelled = () => setResult("The analysis was cancelled.");
    },
  });
  useHostStyles(app, app?.getHostContext());

  if (error || typeof result === "string") {
    const message = typeof result === "string" ? result : "Could not connect to the host.";
    return <main className="app"><p className="notice" role="alert">{message}</p></main>;
  }
  if (!result) {
    return <main className="app"><p className="muted" role="status">Waiting for analysis results…</p></main>;
  }
  // A new host result owns its own form, pending requests and export feedback.
  return <AnalysisSession key={revision} app={app} args={args} initial={result} />;
}

type SessionProps = {
  app: McpApp | null | undefined;
  args: Record<string, unknown>;
  initial: Result;
};

function AnalysisSession({ app, args, initial }: SessionProps) {
  const [state, setState] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportNote, setExportNote] = useState<string | null>(null);

  async function run(enrichment: boolean, terms?: string[]) {
    if (!app || busy) return;
    setBusy(true);
    setError(null);
    const { additional_assumptions: _drop, ...base } = args;
    try {
      const response = await app.callServerTool({
        name: terms ? "compare_predictions" : "predict_functions",
        arguments: {
          ...base,
          generative_enrichment: enrichment,
          ...(terms && { additional_assumptions: terms }),
        },
      });
      const payload = parsePayload(response.structuredContent);
      if (payload.kind === "comparison" && payload.data.status !== "ok") {
        setError(payload.data.message ?? payload.data.status);
        return;
      }
      const next = unpack(payload);
      if (typeof next === "string") setError(next);
      else {
        setState(next);
        setExportNote(null);
      }
    } catch {
      setError(terms ? "The host could not run the comparison." : "The host could not run the prediction.");
    } finally {
      setBusy(false);
    }
  }

  async function onExport() {
    const text = analysisToTsv(state.analysis);
    const name = exportFilename(state.analysis);
    try {
      const result = app
        ? await app.downloadFile({
            contents: [
              { type: "resource", resource: { uri: `file:///${name}`, mimeType: "text/tab-separated-values", text } },
              {
                type: "resource",
                resource: { uri: `file:///${name.replace(/\.tsv$/, ".json")}`, mimeType: "application/json", text: analysisMetadata(state.analysis) },
              },
            ],
          })
        : { isError: true };
      if (!result.isError) {
        setExportNote(`Downloaded ${name}`);
        return;
      }
    } catch {
      // fall through to clipboard
    }
    try {
      await navigator.clipboard.writeText(text);
      setExportNote("Download unavailable; TSV copied to clipboard.");
    } catch {
      setExportNote("Export is not supported by this host.");
    }
  }

  return (
    <View
      analysis={state.analysis}
      comparison={state.comparison}
      comparing={busy}
      compareError={error}
      onCompare={app ? (terms, enrichment) => run(enrichment, terms) : undefined}
      onPredict={app ? (enrichment) => run(enrichment) : undefined}
      onExport={onExport}
      exportNote={exportNote}
    />
  );
}
