import { useCallback, useState } from "react";
import { useApp, useHostStyles } from "@modelcontextprotocol/ext-apps/react";
import type { App as McpApp } from "@modelcontextprotocol/ext-apps";
import { parsePayload, type Analysis, type Comparison } from "./schema";
import { analysisMetadata, analysisToTsv, exportFilename } from "./exportTable";
import { View } from "./View";

type State =
  | { phase: "waiting" }
  | { phase: "ready"; analysis: Analysis; comparison: Comparison | null }
  | { phase: "error"; message: string };

export function App() {
  const [state, setState] = useState<State>({ phase: "waiting" });
  const [args, setArgs] = useState<Record<string, unknown>>({});
  const [comparing, setComparing] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [exportNote, setExportNote] = useState<string | null>(null);

  const accept = useCallback((raw: unknown) => {
    const payload = parsePayload(raw);
    if (payload.kind === "invalid") {
      setState({ phase: "error", message: payload.error });
    } else if (payload.kind === "analysis") {
      setState({ phase: "ready", analysis: payload.data, comparison: null });
    } else {
      const base = payload.data.before ?? payload.data.after;
      if (base) setState({ phase: "ready", analysis: base, comparison: payload.data });
      else setState({ phase: "error", message: payload.data.message ?? "Comparison unavailable." });
    }
  }, []);

  const { app, error } = useApp({
    appInfo: { name: "ProtLoom", version: "0.1.0" },
    capabilities: {},
    onAppCreated: (created: McpApp) => {
      created.ontoolinput = (params) => setArgs((params.arguments as Record<string, unknown>) ?? {});
      created.ontoolresult = (result) => accept(result.structuredContent);
      created.ontoolcancelled = () => setState({ phase: "error", message: "The analysis was cancelled." });
    },
  });
  useHostStyles(app, app?.getHostContext());

  const onCompare = useCallback(
    async (terms: string[], generativeEnrichment: boolean) => {
      if (!app) return;
      setComparing(true);
      setCompareError(null);
      try {
        const { additional_assumptions: _drop, ...base } = args;
        const result = await app.callServerTool({
          name: "compare_predictions",
          arguments: { ...base, additional_assumptions: terms, generative_enrichment: generativeEnrichment },
        });
        const payload = parsePayload(result.structuredContent);
        if (payload.kind === "comparison" && payload.data.status === "ok") {
          setState((s) => (s.phase === "ready" ? { ...s, comparison: payload.data } : s));
        } else {
          setCompareError(payload.kind === "comparison" ? payload.data.message ?? payload.data.status : "Comparison failed.");
        }
      } catch {
        setCompareError("The host could not run the comparison.");
      } finally {
        setComparing(false);
      }
    },
    [app, args],
  );

  const onPredict = useCallback(async (generativeEnrichment: boolean) => {
    if (!app || comparing) return;
    setComparing(true);
    setCompareError(null);
    try {
      const { additional_assumptions: _drop, ...base } = args;
      const result = await app.callServerTool({
        name: "predict_functions",
        arguments: { ...base, generative_enrichment: generativeEnrichment },
      });
      accept(result.structuredContent);
    } catch {
      setCompareError("The host could not run the prediction.");
    } finally {
      setComparing(false);
    }
  }, [app, args, comparing, accept]);

  const onExport = useCallback(async () => {
    if (state.phase !== "ready") return;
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
  }, [app, state]);

  if (error) return <main className="app"><p className="notice" role="alert">Could not connect to the host.</p></main>;
  if (state.phase === "waiting") return <main className="app"><p className="muted" role="status">Waiting for analysis results…</p></main>;
  if (state.phase === "error") return <main className="app"><p className="notice" role="alert">{state.message}</p></main>;
  return (
    <View
      analysis={state.analysis}
      comparison={state.comparison}
      comparing={comparing}
      compareError={compareError}
      onCompare={app ? onCompare : undefined}
      onPredict={app ? onPredict : undefined}
      onExport={onExport}
      exportNote={exportNote}
    />
  );
}
