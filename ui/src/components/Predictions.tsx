import { Fragment, useMemo, useState } from "react";
import type { Analysis, Aspect, Prediction } from "../schema";

type SortKey = "rank" | "score" | "name";

function Evidence({ p }: { p: Prediction }) {
  const e = p.evidence;
  return (
    <div className="evidence small">
      <p>Candidate sources: {Object.entries(e.origins).map(([o, r]) => `${o} (rank ${r})`).join(", ") || "—"}</p>
      {e.eligible_positives != null && <p>Eligible reference proteins with this annotation: {e.eligible_positives}</p>}
      {e.neighbors.length > 0 && (
        <p>
          Similar reference proteins annotated with this term:{" "}
          {e.neighbors.map((n) => `${n.accession} (cos ${n.similarity.toFixed(2)}${n.evidence_codes.length ? `, ${n.evidence_codes.join("/")}` : ""})`).join("; ")}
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
      {p.propagated && <p>Score propagated from a more specific scored term.</p>}
      {p.limitations.map((l) => <p key={l} className="muted">{l}</p>)}
    </div>
  );
}

export function Predictions({ analysis }: { analysis: Analysis }) {
  const groups = analysis.predictions;
  const [aspect, setAspect] = useState<Aspect | undefined>(groups[0]?.aspect);
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState<SortKey>("rank");
  const [expanded, setExpanded] = useState<string | null>(null);
  const group = groups.find((g) => g.aspect === aspect) ?? groups[0];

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

  if (!groups.length) return null;
  return (
    <section aria-labelledby="pred-h">
      <div className="section-head">
        <h2 id="pred-h">Predicted functions</h2>
        <div role="tablist" aria-label="GO aspect" className="tabs">
          {groups.map((g) => (
            <button key={g.aspect} type="button" role="tab" aria-selected={g.aspect === group?.aspect}
              onClick={() => { setAspect(g.aspect); setExpanded(null); }}>
              {g.aspect}
            </button>
          ))}
        </div>
      </div>
      {group && group.outcome !== "predicted" ? (
        <p className="muted">{group.message ?? "No predictions for this aspect."}</p>
      ) : (
        <>
          <div className="controls">
            <label className="small">
              Filter <input type="search" value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="GO ID or term" />
            </label>
            <span className="muted small">
              {group?.context && `Context ${group.context.rows} rows (${group.context.positives}+/${group.context.negatives}−), ${group.context.knowledge_category}, policy ${group.context.policy}`}
            </span>
          </div>
          <table className="table">
            <caption className="sr-only">Predicted GO terms for {group?.aspect}</caption>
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
                    <tr className="evidence-row"><td colSpan={4}><Evidence p={p} /></td></tr>
                  )}
                </Fragment>
              ))}
              {rows.length === 0 && <tr><td colSpan={4} className="muted">No terms match the filter.</td></tr>}
            </tbody>
          </table>
          <p className="muted small">Model scores rank candidates; they are not probabilities or experimental evidence. * propagated.</p>
        </>
      )}
    </section>
  );
}
