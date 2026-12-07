import { useState } from "react";
import { Braces, FileDown, ImageDown, Search } from "lucide-react";
import { coordKey } from "../rl/engine";
import type { Algorithm, CellKind, MapConfig } from "../types/rl";

const ACTION_INFO: Record<number, { arrow: string; label: string }> = {
  0: { arrow: "↑", label: "UP" },
  1: { arrow: "↓", label: "DOWN" },
  2: { arrow: "→", label: "RIGHT" },
  3: { arrow: "←", label: "LEFT" },
};

const EQUATIONS: Record<Algorithm, { formula: string; summary: string }> = {
  "Q-Learning": {
    formula: "Q(s,a) ← Q(s,a) + α [ r + γ maxₐ′ Q(s′,a′) − Q(s,a) ]",
    summary:
      "Off-policy update bootstrapping toward the greedy maximum value of the next state, learning the optimal path independently of exploration noise.",
  },
  SARSA: {
    formula: "Q(s,a) ← Q(s,a) + α [ r + γ Q(s′,a′) − Q(s,a) ]",
    summary:
      "On-policy update using the actual next action a′ chosen by the ε-greedy policy, naturally steering away from hazardous edges during exploration.",
  },
  "Double Q": {
    formula: "Q₁(s,a) ← Q₁(s,a) + α [ r + γ Q₂(s′, argmaxₐ′ Q₁(s′,a′)) − Q₁(s,a) ]",
    summary:
      "Maintains two decoupled estimators (Q₁, Q₂) and swaps action selection vs evaluation randomly on each step to curb maximization bias.",
  },
};

function downloadCsv(filename: string, headers: string[], rows: (string | number)[][]): void {
  const csv = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function TableView({
  algorithm,
  mapConfig,
  qTable,
  rewards,
  onDownloadReportPng,
}: {
  algorithm: Algorithm;
  mapConfig: MapConfig;
  qTable: number[][];
  rewards: number[];
  onDownloadReportPng?: () => void;
}) {
  const [query, setQuery] = useState("");
  const obstacleSet = new Set(mapConfig.obstacles.map(([r, c]) => coordKey(r, c)));
  const hazardSet = new Set(mapConfig.hazards.map(([r, c]) => coordKey(r, c)));
  const portalSet = new Set(mapConfig.portals.map((p) => coordKey(p.from[0], p.from[1])));
  const startKey = coordKey(mapConfig.start[0], mapConfig.start[1]);
  const goalKey = coordKey(mapConfig.goal[0], mapConfig.goal[1]);

  const cellKindAt = (r: number, c: number): CellKind => {
    const key = coordKey(r, c);
    if (key === startKey) return "start";
    if (key === goalKey) return "goal";
    if (obstacleSet.has(key)) return "wall";
    if (hazardSet.has(key)) return "hazard";
    if (portalSet.has(key)) return "portal";
    return "empty";
  };

  const rows = qTable.map((vals, state) => {
    const r = Math.floor(state / mapConfig.cols);
    const c = state % mapConfig.cols;
    const kind = cellKindAt(r, c);
    const v = Math.max(...vals);
    const bestIdx = vals.indexOf(v);
    return { state, r, c, kind, vals, v, bestIdx };
  });

  const q = query.trim().toLowerCase();
  const filtered = rows.filter((row) => {
    if (!q) return true;
    const label = `s${row.state.toString().padStart(2, "0")} (${row.r}, ${row.c}) ${row.kind}`.toLowerCase();
    return label.includes(q);
  });

  const eq = EQUATIONS[algorithm];

  const handleExportQ = () => {
    downloadCsv(
      `${mapConfig.name}-${algorithm.toLowerCase().replace(/\s+/g, "_")}-qtable.csv`,
      ["state", "row", "col", "cell_type", "Q_UP", "Q_DOWN", "Q_RIGHT", "Q_LEFT", "V_s", "best_action"],
      rows.map((r) => [
        r.state,
        r.r,
        r.c,
        r.kind,
        r.vals[0].toFixed(4),
        r.vals[1].toFixed(4),
        r.vals[2].toFixed(4),
        r.vals[3].toFixed(4),
        r.v.toFixed(4),
        ACTION_INFO[r.bestIdx].label,
      ]),
    );
  };

  const handleExportRewards = () => {
    downloadCsv(
      `${mapConfig.name}-${algorithm.toLowerCase().replace(/\s+/g, "_")}-rewards.csv`,
      ["episode", "reward"],
      rewards.map((val, idx) => [idx + 1, val.toFixed(2)]),
    );
  };

  return (
    <section className="subview">
      <div className="subview-head">
        <div>
          <span className="eyebrow">STATE-ACTION INSPECTOR / 03</span>
          <h1>Q-Table &amp; update logic.</h1>
          <p>Inspect learned utility estimates for every state-action pair in {mapConfig.label}.</p>
        </div>
        <div className="export-buttons">
          {onDownloadReportPng && (
            <button type="button" disabled={rewards.length === 0} onClick={onDownloadReportPng}>
              <ImageDown size={15} /> REPORT PNG
            </button>
          )}
          <button type="button" onClick={handleExportQ}>
            <FileDown size={15} /> Q-TABLE CSV
          </button>
          <button type="button" onClick={handleExportRewards}>
            <FileDown size={15} /> REWARDS CSV
          </button>
        </div>
      </div>

      <article className="bellman">
        <div className="bellman-icon">
          <Braces />
        </div>
        <div>
          <span className="eyebrow">{algorithm.toUpperCase()} / BELLMAN UPDATE</span>
          <h2>{eq.formula}</h2>
          <p>{eq.summary}</p>
        </div>
        <span className="badge good">ACTIVE EQUATION</span>
      </article>

      <div className="table-actions">
        <label>
          <Search size={15} />
          <input
            placeholder="Filter by coordinate (e.g. 2, 3), state S04, or cell type…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <span>
          {filtered.length} OF {rows.length} STATES · 4 ACTIONS / STATE
        </span>
      </div>

      <div className="q-table-wrap">
        <table>
          <thead>
            <tr>
              {["STATE", "COORD", "CELL TYPE", "Q(↑ UP)", "Q(↓ DOWN)", "Q(→ RIGHT)", "Q(← LEFT)", "V(s)", "BEST ACTION"].map(
                (h) => (
                  <th key={h}>{h}</th>
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {filtered.map((row) => (
              <tr key={row.state}>
                <td>
                  <b>S{row.state.toString().padStart(2, "0")}</b>
                </td>
                <td>
                  ({row.r}, {row.c})
                </td>
                <td>
                  <span className={`badge ${row.kind === "hazard" ? "red" : row.kind === "goal" ? "good" : ""}`}>
                    {row.kind.toUpperCase()}
                  </span>
                </td>
                {row.vals.map((val, actionIdx) => (
                  <td key={actionIdx} className={actionIdx === row.bestIdx ? "best-cell" : ""}>
                    {val.toFixed(3)}
                  </td>
                ))}
                <td>
                  <b>{row.v.toFixed(3)}</b>
                </td>
                <td>
                  <span className="badge good">
                    {ACTION_INFO[row.bestIdx].arrow} {ACTION_INFO[row.bestIdx].label}
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
