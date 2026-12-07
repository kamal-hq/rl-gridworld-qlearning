import { Activity, BarChart3, ImageDown } from "lucide-react";
import { coordKey } from "../rl/engine";
import { downloadComparePng } from "../rl/plotExport";
import type { BenchmarkEntry, HyperParams, MapConfig } from "../types/rl";

// Action index mapping: 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT
const ACTION_ARROW: Record<number, string> = {
  0: "↑",
  1: "↓",
  2: "→",
  3: "←",
};

function OverlayCurvesChart({ entries }: { entries: BenchmarkEntry[] }) {
  const allVals = entries.flatMap((e) => e.movingAvg);
  const minVal = allVals.length ? Math.min(...allVals) : -30;
  const maxVal = allVals.length ? Math.max(...allVals) : 10;
  const span = Math.max(1, maxVal - minVal);

  const toPoints = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = arr.length > 1 ? (i / (arr.length - 1)) * 100 : 0;
        const y = 41 - ((v - minVal) / span) * 37;
        return `${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");

  return (
    <svg className="chart-svg" viewBox="0 0 100 44" preserveAspectRatio="none" aria-label="Algorithm comparison curves">
      <path d="M0 41H100 M0 22H100 M25 0V44 M50 0V44 M75 0V44" className="chart-grid" />
      {entries.map((entry) => (
        <polyline
          key={entry.algorithm}
          points={toPoints(entry.movingAvg)}
          fill="none"
          stroke={entry.color}
          strokeWidth="1.8"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </svg>
  );
}

export function CompareView({
  mapConfig,
  params,
  entries,
  reachable,
  onRunBenchmark,
}: {
  mapConfig: MapConfig;
  params: HyperParams;
  entries: BenchmarkEntry[];
  reachable: boolean;
  onRunBenchmark: () => void;
}) {
  const obstacleSet = new Set(mapConfig.obstacles.map(([r, c]) => coordKey(r, c)));
  const hazardSet = new Set(mapConfig.hazards.map(([r, c]) => coordKey(r, c)));
  const portalMap = new Map(mapConfig.portals.map((p) => [coordKey(p.from[0], p.from[1]), p]));
  const startKey = coordKey(mapConfig.start[0], mapConfig.start[1]);
  const goalKey = coordKey(mapConfig.goal[0], mapConfig.goal[1]);

  const qEntry = entries.find((e) => e.algorithm === "Q-Learning");
  const sarsaEntry = entries.find((e) => e.algorithm === "SARSA");
  const observationText =
    qEntry && sarsaEntry
      ? sarsaEntry.hazardHits < qEntry.hazardHits
        ? `On-policy SARSA recorded ${sarsaEntry.hazardHits} hazard hits vs ${qEntry.hazardHits} for Q-Learning, steering around risk during exploration.`
        : mapConfig.hazards.length === 0
          ? `All three algorithms converged on ${mapConfig.label}; add hazards or increase slip noise to highlight Q-Learning vs SARSA risk trade-offs.`
          : `Q-Learning averaged ${qEntry.meanLast20.toFixed(2)} over the last 20 episodes while SARSA averaged ${sarsaEntry.meanLast20.toFixed(2)}.`
      : "Run the benchmark to compare policy safety and convergence speed.";

  return (
    <section className="subview">
      <div className="subview-head">
        <div>
          <span className="eyebrow">BENCHMARK WORKBENCH / 02</span>
          <h1>Compare learning behavior.</h1>
          <p>Same environment. Same seed. Three different paths to convergence.</p>
        </div>
        <div className="subview-actions">
          <button
            type="button"
            className="export-png-btn"
            disabled={entries.length === 0}
            onClick={() => downloadComparePng(mapConfig, params, entries)}
          >
            <ImageDown size={15} /> DOWNLOAD PNG
          </button>
          <button type="button" className="run-benchmark" disabled={!reachable} onClick={onRunBenchmark}>
            <BarChart3 size={17} /> RUN BENCHMARK
          </button>
        </div>
      </div>

      <div className="summary-strip">
        <span className={`badge ${reachable ? "good" : "red"}`}>{mapConfig.label.toUpperCase()}</span>
        <span>
          α <b>{params.alpha.toFixed(2)}</b>
        </span>
        <span>
          γ <b>{params.gamma.toFixed(2)}</b>
        </span>
        <span>
          SLIP <b>{Math.round(params.slipProb * 100)}%</b>
        </span>
        <span>
          EPISODES <b>{params.episodes}</b>
        </span>
        <span>
          SEED <b>{params.seed}</b>
        </span>
      </div>

      <div className="compare-grid">
        {entries.map((entry) => {
          const pathSet = new Set(entry.greedyPath.map(([r, c]) => coordKey(r, c)));
          const maxV = Math.max(...entry.values, 1);
          const minV = Math.min(...entry.values, 0);
          const spanV = Math.max(1, maxV - minV);

          return (
            <article className="algo-card" key={entry.algorithm}>
              <div className="algo-title">
                <div>
                  <span style={{ background: entry.color }} />
                  <h2>{entry.algorithm}</h2>
                </div>
                <span className="badge">{entry.typeLabel}</span>
              </div>

              <div
                className="mini-world"
                style={{ gridTemplateColumns: `repeat(${mapConfig.cols}, 1fr)` }}
              >
                {Array.from({ length: mapConfig.rows * mapConfig.cols }, (_, idx) => {
                  const r = Math.floor(idx / mapConfig.cols);
                  const c = idx % mapConfig.cols;
                  const key = coordKey(r, c);
                  const isStart = key === startKey;
                  const isGoal = key === goalKey;
                  const isWall = obstacleSet.has(key);
                  const isHazard = hazardSet.has(key);
                  const isPortal = portalMap.has(key);
                  const onPath = pathSet.has(key);
                  const norm = (entry.values[idx] - minV) / spanV;

                  const cls = isWall
                    ? "mini-wall"
                    : isHazard
                      ? "danger"
                      : isStart
                        ? "mini-start"
                        : isGoal
                          ? "mini-goal"
                          : isPortal
                            ? "mini-portal"
                            : onPath
                              ? "mini-path"
                              : "";

                  return (
                    <div
                      key={idx}
                      className={cls}
                      style={!isWall && !isHazard && !isStart && !isGoal ? { opacity: 0.35 + norm * 0.65 } : undefined}
                    >
                      {isStart
                        ? "S"
                        : isGoal
                          ? "G"
                          : isWall
                            ? "×"
                            : isHazard
                              ? "!"
                              : isPortal
                                ? "P"
                                : ACTION_ARROW[entry.policy[idx]]}
                    </div>
                  );
                })}
              </div>

              <div className="algo-stats">
                <div>
                  <span>MEAN / 20</span>
                  <b className={entry.meanLast20 >= 0 ? "positive" : "negative"}>
                    {entry.meanLast20.toFixed(2)}
                  </b>
                </div>
                <div>
                  <span>GREEDY STEPS</span>
                  <b>{entry.reachedGoal ? entry.greedySteps : "—"}</b>
                </div>
                <div>
                  <span>HAZARD HITS</span>
                  <b className={entry.hazardHits > 0 ? "negative" : ""}>{entry.hazardHits}</b>
                </div>
              </div>
            </article>
          );
        })}
      </div>

      <div className="benchmark-bottom">
        <article className="curve-panel">
          <div className="card-title">
            <div>
              <span className="eyebrow">OVERLAY / MOVING AVERAGE (20 EP)</span>
              <h2>Reward convergence</h2>
            </div>
            <div className="legend">
              {entries.map((e) => (
                <span key={e.algorithm}>
                  <i style={{ background: e.color }} />
                  {e.algorithm}
                </span>
              ))}
            </div>
          </div>
          <OverlayCurvesChart entries={entries} />
          <div className="chart-labels">
            <span>EP 1</span>
            <span>EP {Math.round(params.episodes / 2)}</span>
            <span>EP {params.episodes}</span>
          </div>
        </article>

        <article className="finding">
          <Activity />
          <span>LIVE OBSERVATION</span>
          <h3>{sarsaEntry && qEntry && sarsaEntry.hazardHits < qEntry.hazardHits ? "SARSA learns a safer route under exploration." : "Convergence & policy trade-offs."}</h3>
          <p>{observationText}</p>
        </article>
      </div>
    </section>
  );
}
