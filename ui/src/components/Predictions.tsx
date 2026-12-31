import { Fragment, useMemo, useState } from "react";
import type { Analysis, Aspect, Prediction } from "../schema";
import { ASPECT_NAMES } from "../schema";

type SortKey = "rank" | "score" | "name";
const QUESTIONS: Record<Aspect, string> = {
  MF: "What might this protein do?",
  BP: "Which processes might it contribute to?",
  CC: "Where might this protein be found?",
};

function Evidence({ p, neural }: { p: Prediction; neural: boolean }) {
  const e = p.evidence;
  const components = [
    p.neighbor_score != null && `sequence support ${p.neighbor_score.toFixed(3)}`,
    p.annotation_score != null && `annotation support ${p.annotation_score.toFixed(3)}`,
  ].filter(Boolean);
  return (
    <div className="evidence small">
      {neural && p.transfer_score != null && (
        <p>25% transfer ({p.transfer_score.toFixed(3)}) + 75% MLP ({p.mlp_score?.toFixed(3) ?? "no output, counted as zero"})</p>
      )}
      {components.length > 0 && <p>Transfer votes · {components.join(" · ")}</p>}
      <p>Candidate sources: {Object.entries(e.origins).map(([o, r]) => `${o} (rank ${r})`).join(", ") || "—"}</p>
      {e.eligible_positives != null && <p>Eligible reference proteins with this annotation: {e.eligible_positives}</p>}
      {e.neighbors.length > 0 && (
        <p>
          Similar reference proteins annotated with this term:{" "}
          {e.neighbors.map((n) => `${n.accession} (${n.source === "annotation" ? "GO overlap" : "cos"} ${n.similarity.toFixed(2)}${n.evidence_codes.length ? `, ${n.evidence_codes.join("/")}` : ""})`).join("; ")}
        </p>
      )}
      {e.prototype_support != null && (
        <p>Function prototype: {e.prototype_support} supporting proteins, similarity {e.prototype_similarity?.toFixed(2)}</p>
      )}
      {e.related_known_term && <p>Related known term: {e.related_known_term}</p>}
      {e.additional.map((a) => (
        <p key={a.source}>
          {a.experimental ? <span className="tag">Experimental evidence</span> : <span className="tag">Structural support</span>}{" "}
          {a.support.length ? a.support.join(", ") : a.source}
          {a.version ? ` (${a.version})` : ""}
          <span className="muted"> — {a.limitations.join(" ")}</span>
        </p>
      ))}
      {p.propagated && <p>The MLP component inherited a higher score from a more specific term.</p>}
      {p.limitations.map((l) => <p key={l} className="muted">{l}</p>)}
    </div>
  );
}

export function Predictions({ analysis }: { analysis: Analysis }) {
  const groups = analysis.predictions;
  const [aspect, setAspect] = useState<Aspect>();
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState<SortKey>("rank");
  const [expanded, setExpanded] = useState<string | null>(null);
  const group =
    groups.find((g) => g.aspect === aspect) ??
    groups.find((g) => g.aspect === "MF" && g.outcome === "predicted") ??
    groups.find((g) => g.outcome === "predicted") ??
    groups[0];

  const rows = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    const items = (group?.predictions ?? []).filter(
      (p) => !needle || p.go_id.toLowerCase().includes(needle) || p.name.toLowerCase().includes(needle),
    );
    const cmp: Record<SortKey, (a: Prediction, b: Prediction) => number> = {
      rank: (a, b) => a.rank - b.rank,
      score: (a, b) => b.score - a.score || a.rank - b.rank,
      name: (a, b) => a.name.localeCompare(b.name),
    };
    return [...items].sort(cmp[sort]);
  }, [group, filter, sort]);

  if (!group) return null;
  const top = group.predictions.slice(0, 3);
  return (
    <section aria-labelledby="pred-h">
      <div className="section-head">
        <h2 id="pred-h">Model predictions</h2>
        {groups.length > 1 && <div role="tablist" aria-label="Prediction category" className="tabs">
          {groups.map((g) => (
            <button key={g.aspect} type="button" role="tab" aria-selected={g.aspect === group.aspect}
              onClick={() => { setAspect(g.aspect); setExpanded(null); }}>
              {ASPECT_NAMES[g.aspect]}
            </button>
          ))}
        </div>}
      </div>
      <h3 className="question">{QUESTIONS[group.aspect]}</h3>
      {group.outcome !== "predicted" || !top.length ? (
        <p className="muted">{group.message ?? "No eligible terms were found in this category."}</p>
      ) : (
        <>
          <ul className="highlights">
            {top.map((p) => (
              <li key={p.go_id}>
                <strong>{p.name}</strong>
                {p.propagated && <span className="muted small"> From a more specific prediction</span>}
              </li>
            ))}
          </ul>
          <p className="muted small">{group.mlp_head ? "Scores combine 25% neighbor support and 75% MLP output. The listed proteins explain the neighbor vote." : "Scores reflect support from similar proteins."} Recorded annotations are shown separately.</p>
          <details className="disclosure">
            <summary>All ranked terms and evidence ({group.predictions.length})</summary>
            <div className="controls">
              <label className="small">
                Filter <input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="GO ID or term" />
              </label>
              <span className="muted small">
                {group.context && `Context: ${group.context.rows} examples (${group.context.positives} labeled positive, ${group.context.negatives} provisionally negative), ${group.context.knowledge_category}, ${group.context.policy} selection`}
              </span>
            </div>
            <table className="table">
              <caption className="sr-only">Predicted GO terms for {group.aspect}</caption>
              <thead>
                <tr>
                  <th scope="col"><button type="button" className="th" onClick={() => setSort("rank")} aria-pressed={sort === "rank"}>#</button></th>
                  <th scope="col">GO ID</th>
                  <th scope="col"><button type="button" className="th" onClick={() => setSort("name")} aria-pressed={sort === "name"}>Term</button></th>
                  <th scope="col" className="num"><button type="button" className="th" onClick={() => setSort("score")} aria-pressed={sort === "score"}>Score</button></th>
                </tr>
              </thead>
              <tbody>
                {rows.map((p) => (
                  <Fragment key={p.go_id}>
                    <tr>
                      <td className="muted">{p.rank}</td>
                      <td className="mono">{p.go_id}</td>
                      <td>
                        <button type="button" className="link" aria-expanded={expanded === p.go_id}
                          onClick={() => setExpanded(expanded === p.go_id ? null : p.go_id)}>
                          {p.name}
                        </button>
                      </td>
                      <td className="num mono">{p.score.toFixed(3)}{p.propagated ? "*" : ""}</td>
                    </tr>
                    {expanded === p.go_id && (
                      <tr className="evidence-row"><td colSpan={4}><Evidence p={p} neural={!!group.mlp_head} /></td></tr>
                    )}
                  </Fragment>
                ))}
                {rows.length === 0 && <tr><td colSpan={4} className="muted">No terms match the filter.</td></tr>}
              </tbody>
            </table>
            <p className="muted small">Scores indicate relative support for each term. * propagated.</p>
          </details>
        </>
      )}
    </section>
  );
}
