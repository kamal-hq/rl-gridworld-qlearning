import { computeMovingAvg, coordKey } from "./engine";
import type { Algorithm, BenchmarkEntry, Coord, HyperParams, MapConfig } from "../types/rl";

export interface TrainingReportInput {
  mapConfig: MapConfig;
  algorithm: Algorithm;
  params: HyperParams;
  qTable: number[][];
  rewards: number[];
  stepsHistory: number[];
  epsilonHistory: number[];
  greedyPath: Coord[];
  greedyReached: boolean;
  greedySteps: number | null;
}

const FONT_SANS = '"DejaVu Sans", "Segoe UI", system-ui, -apple-system, sans-serif';
const FONT_MONO = '"DejaVu Sans Mono", "Consolas", ui-monospace, monospace';

// Normalized Viridis LUT stops (7-stop piecewise linear interpolation)
const VIRIDIS_STOPS: [number, number, number][] = [
  [68, 1, 84],
  [65, 68, 135],
  [42, 120, 142],
  [34, 168, 132],
  [122, 209, 81],
  [189, 223, 38],
  [253, 231, 37],
];

function viridisRgb(norm: number): string {
  const t = Math.max(0, Math.min(1, norm));
  const scaled = t * (VIRIDIS_STOPS.length - 1);
  const idx = Math.min(VIRIDIS_STOPS.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = VIRIDIS_STOPS[idx];
  const b = VIRIDIS_STOPS[idx + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * frac);
  const g = Math.round(a[1] + (b[1] - a[1]) * frac);
  const bl = Math.round(a[2] + (b[2] - a[2]) * frac);
  return `rgb(${r}, ${g}, ${bl})`;
}

function triggerPngDownload(canvas: HTMLCanvasElement, filename: string): void {
  const url = canvas.toDataURL("image/png");
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function computeNiceTicks(min: number, max: number, count = 5): number[] {
  const span = Math.max(1e-6, max - min);
  const rawStep = span / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceNorm = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  const step = niceNorm * mag;
  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    ticks.push(Number(v.toFixed(4)));
  }
  return ticks.length >= 2 ? ticks : [min, max];
}

function drawAxesFrame(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  title: string,
  xLabel: string,
  yLabel: string,
): void {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(x, y, w, h);

  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(x, y, w, h);

  ctx.fillStyle = "#111827";
  ctx.font = `700 16px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.fillText(title, x + w / 2, y - 14);

  ctx.font = `500 12px ${FONT_SANS}`;
  ctx.fillStyle = "#374151";
  ctx.fillText(xLabel, x + w / 2, y + h + 36);

  ctx.save();
  ctx.translate(x - 44, y + h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

function drawRewardPlot(
  ctx: CanvasRenderingContext2D,
  box: { x: number; y: number; w: number; h: number },
  rewards: number[],
): void {
  const { x, y, w, h } = box;
  drawAxesFrame(ctx, x, y, w, h, "Episode Return & Moving Average (MA-20)", "Episode", "Total Reward");

  const data = rewards.length ? rewards : [0];
  const ma = computeMovingAvg(data, 20);
  const rawMin = Math.min(...data, ...ma, -5);
  const rawMax = Math.max(...data, ...ma, 5);
  const pad = Math.max(1, (rawMax - rawMin) * 0.1);
  const yMin = rawMin - pad;
  const yMax = rawMax + pad;
  const span = Math.max(1e-6, yMax - yMin);

  const mapX = (i: number) => x + (data.length > 1 ? (i / (data.length - 1)) * w : w / 2);
  const mapY = (v: number) => y + h - ((v - yMin) / span) * h;

  // Horizontal grid + Y ticks
  const yTicks = computeNiceTicks(yMin, yMax, 5);
  ctx.font = `400 11px ${FONT_MONO}`;
  for (const tv of yTicks) {
    const ty = mapY(tv);
    ctx.save();
    ctx.strokeStyle = tv === 0 ? "#9ca3af" : "#e5e7eb";
    ctx.setLineDash(tv === 0 ? [4, 4] : [3, 4]);
    ctx.beginPath();
    ctx.moveTo(x, ty);
    ctx.lineTo(x + w, ty);
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "#111827";
    ctx.beginPath();
    ctx.moveTo(x - 5, ty);
    ctx.lineTo(x, ty);
    ctx.stroke();

    ctx.fillStyle = "#374151";
    ctx.textAlign = "right";
    ctx.fillText(tv.toFixed(Math.abs(tv) < 10 ? 1 : 0), x - 9, ty + 4);
  }

  // Vertical grid + X ticks
  const xTickCount = 5;
  ctx.textAlign = "center";
  for (let i = 0; i <= xTickCount; i++) {
    const epVal = Math.round(1 + ((data.length - 1) * i) / xTickCount);
    const tx = x + (w * i) / xTickCount;
    ctx.save();
    ctx.strokeStyle = "#e5e7eb";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(tx, y);
    ctx.lineTo(tx, y + h);
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "#111827";
    ctx.beginPath();
    ctx.moveTo(tx, y + h);
    ctx.lineTo(tx, y + h + 5);
    ctx.stroke();
    ctx.fillStyle = "#374151";
    ctx.fillText(String(epVal), tx, y + h + 18);
  }

  // Raw return trace
  ctx.save();
  ctx.beginPath();
  data.forEach((v, i) => {
    const px = mapX(i);
    const py = mapY(v);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "rgba(37, 99, 235, 0.28)";
  ctx.lineWidth = 1.4;
  ctx.stroke();
  ctx.restore();

  // Moving average curve
  ctx.save();
  ctx.beginPath();
  ma.forEach((v, i) => {
    const px = mapX(i);
    const py = mapY(v);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 2.6;
  ctx.stroke();
  ctx.restore();

  // Legend box
  const lx = x + w - 196;
  const ly = y + 10;
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.strokeStyle = "#d1d5db";
  ctx.lineWidth = 1;
  ctx.fillRect(lx, ly, 184, 46);
  ctx.strokeRect(lx, ly, 184, 46);
  ctx.textAlign = "left";
  ctx.font = `500 11px ${FONT_SANS}`;
  ctx.strokeStyle = "rgba(37, 99, 235, 0.45)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(lx + 10, ly + 15);
  ctx.lineTo(lx + 32, ly + 15);
  ctx.stroke();
  ctx.fillStyle = "#111827";
  ctx.fillText("Episode Reward", lx + 38, ly + 19);

  ctx.strokeStyle = "#1d4ed8";
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(lx + 10, ly + 33);
  ctx.lineTo(lx + 32, ly + 33);
  ctx.stroke();
  ctx.fillText("Moving Avg (20 ep)", lx + 38, ly + 37);
}

function drawStepsAndEpsilonPlot(
  ctx: CanvasRenderingContext2D,
  box: { x: number; y: number; w: number; h: number },
  stepsHistory: number[],
  epsilonHistory: number[],
): void {
  const { x, y, w, h } = box;
  drawAxesFrame(ctx, x, y, w, h, "Steps per Episode & Epsilon Decay", "Episode", "Steps / Episode");

  const steps = stepsHistory.length ? stepsHistory : [0];
  const eps = epsilonHistory.length ? epsilonHistory : steps.map(() => 0.05);
  const sMax = Math.max(...steps, 10) * 1.08;
  const mapX = (i: number) => x + (steps.length > 1 ? (i / (steps.length - 1)) * w : w / 2);
  const mapYSteps = (v: number) => y + h - (v / sMax) * h;
  const mapYEps = (v: number) => y + h - Math.max(0, Math.min(1, v)) * h;

  const yTicks = computeNiceTicks(0, sMax, 5);
  ctx.font = `400 11px ${FONT_MONO}`;
  for (const tv of yTicks) {
    const ty = mapYSteps(tv);
    ctx.save();
    ctx.strokeStyle = "#e5e7eb";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(x, ty);
    ctx.lineTo(x + w, ty);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#374151";
    ctx.textAlign = "right";
    ctx.fillText(String(Math.round(tv)), x - 8, ty + 4);
  }

  // Right y-axis ticks for Epsilon (0.0 .. 1.0)
  ctx.textAlign = "left";
  for (const ev of [0, 0.25, 0.5, 0.75, 1]) {
    const ty = mapYEps(ev);
    ctx.strokeStyle = "#ea580c";
    ctx.beginPath();
    ctx.moveTo(x + w, ty);
    ctx.lineTo(x + w + 5, ty);
    ctx.stroke();
    ctx.fillStyle = "#c2410c";
    ctx.fillText(ev.toFixed(2), x + w + 8, ty + 4);
  }

  ctx.save();
  ctx.translate(x + w + 46, y + h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = "#c2410c";
  ctx.font = `500 12px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.fillText("Exploration ε", 0, 0);
  ctx.restore();

  // X ticks
  ctx.font = `400 11px ${FONT_MONO}`;
  ctx.textAlign = "center";
  for (let i = 0; i <= 5; i++) {
    const epVal = Math.round(1 + ((steps.length - 1) * i) / 5);
    const tx = x + (w * i) / 5;
    ctx.fillStyle = "#374151";
    ctx.fillText(String(epVal), tx, y + h + 18);
  }

  // Steps curve (teal)
  ctx.save();
  ctx.beginPath();
  steps.forEach((v, i) => {
    const px = mapX(i);
    const py = mapYSteps(v);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();

  // Epsilon dashed trace (orange)
  ctx.save();
  ctx.setLineDash([6, 4]);
  ctx.beginPath();
  eps.forEach((v, i) => {
    const px = mapX(i);
    const py = mapYEps(v);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "#ea580c";
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.restore();

  // Legend
  const lx = x + w - 165;
  const ly = y + 10;
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.strokeStyle = "#d1d5db";
  ctx.fillRect(lx, ly, 153, 46);
  ctx.strokeRect(lx, ly, 153, 46);
  ctx.textAlign = "left";
  ctx.font = `500 11px ${FONT_SANS}`;
  ctx.strokeStyle = "#0f766e";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(lx + 10, ly + 15);
  ctx.lineTo(lx + 30, ly + 15);
  ctx.stroke();
  ctx.fillStyle = "#111827";
  ctx.fillText("Steps / Ep", lx + 36, ly + 19);

  ctx.save();
  ctx.setLineDash([5, 3]);
  ctx.strokeStyle = "#ea580c";
  ctx.beginPath();
  ctx.moveTo(lx + 10, ly + 33);
  ctx.lineTo(lx + 30, ly + 33);
  ctx.stroke();
  ctx.restore();
  ctx.fillText("Epsilon (ε)", lx + 36, ly + 37);
}

function drawHeatmapGrid(
  ctx: CanvasRenderingContext2D,
  box: { x: number; y: number; w: number; h: number },
  mapConfig: MapConfig,
  qTable: number[][],
  greedyPath: Coord[],
  title: string,
): void {
  const { x, y, w, h } = box;
  const cbarW = 18;
  const gridAreaW = w - 42;
  const cellSize = Math.min(gridAreaW / mapConfig.cols, h / mapConfig.rows);
  const gridW = cellSize * mapConfig.cols;
  const gridH = cellSize * mapConfig.rows;
  const gx = x + (gridAreaW - gridW) / 2;
  const gy = y + (h - gridH) / 2;

  ctx.fillStyle = "#111827";
  ctx.font = `700 16px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.fillText(title, gx + gridW / 2, gy - 14);

  const obstacleSet = new Set(mapConfig.obstacles.map(([r, c]) => coordKey(r, c)));
  const hazardSet = new Set(mapConfig.hazards.map(([r, c]) => coordKey(r, c)));
  const portalSet = new Set(mapConfig.portals.map((p) => coordKey(p.from[0], p.from[1])));
  const pathSet = new Set(greedyPath.map(([r, c]) => coordKey(r, c)));
  const startKey = coordKey(mapConfig.start[0], mapConfig.start[1]);
  const goalKey = coordKey(mapConfig.goal[0], mapConfig.goal[1]);

  const values = qTable.map((row) => Math.max(...row));
  const vMin = Math.min(...values, 0);
  const vMax = Math.max(...values, 1);
  const span = Math.max(1e-6, vMax - vMin);
  const arrowGlyph = ["↑", "↓", "→", "←"];

  for (let r = 0; r < mapConfig.rows; r++) {
    for (let c = 0; c < mapConfig.cols; c++) {
      const idx = r * mapConfig.cols + c;
      const key = coordKey(r, c);
      const cx = gx + c * cellSize;
      const cy = gy + r * cellSize;
      const val = values[idx] ?? 0;
      const norm = (val - vMin) / span;

      const isWall = obstacleSet.has(key);
      const isHazard = hazardSet.has(key);
      const isStart = key === startKey;
      const isGoal = key === goalKey;
      const isPortal = portalSet.has(key);

      if (isWall) ctx.fillStyle = "#1f2937";
      else if (isHazard) ctx.fillStyle = "#991b1b";
      else if (isGoal) ctx.fillStyle = "#facc15";
      else if (isStart) ctx.fillStyle = "#10b981";
      else if (isPortal) ctx.fillStyle = "#7e22ce";
      else ctx.fillStyle = viridisRgb(norm);

      ctx.fillRect(cx, cy, cellSize, cellSize);
      ctx.strokeStyle = pathSet.has(key) && !isStart && !isGoal ? "#ffffff" : "rgba(255,255,255,0.22)";
      ctx.lineWidth = pathSet.has(key) ? 2 : 0.8;
      ctx.strokeRect(cx, cy, cellSize, cellSize);

      const bestAct = qTable[idx] ? qTable[idx].indexOf(Math.max(...qTable[idx])) : 0;
      const textDark = (!isWall && !isHazard && !isPortal && norm > 0.68) || isGoal;
      ctx.fillStyle = textDark ? "#0f172a" : "#f8fafc";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      const label = isWall
        ? "×"
        : isHazard
          ? "!"
          : isStart
            ? "S"
            : isGoal
              ? "G"
              : isPortal
                ? "P"
                : arrowGlyph[bestAct];

      ctx.font = `700 ${Math.max(12, Math.round(cellSize * 0.34))}px ${FONT_MONO}`;
      ctx.fillText(label, cx + cellSize / 2, cy + cellSize / 2 - (cellSize > 48 ? 6 : 0));

      if (!isWall && cellSize >= 46) {
        ctx.font = `500 ${Math.max(9, Math.round(cellSize * 0.17))}px ${FONT_MONO}`;
        ctx.fillText(val.toFixed(1), cx + cellSize / 2, cy + cellSize * 0.78);
      }
    }
  }

  ctx.textBaseline = "alphabetic";
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.4;
  ctx.strokeRect(gx, gy, gridW, gridH);

  // Calibrated vertical colorbar
  const cbX = gx + gridW + 14;
  for (let py = 0; py < gridH; py++) {
    const t = 1 - py / Math.max(1, gridH - 1);
    ctx.fillStyle = viridisRgb(t);
    ctx.fillRect(cbX, gy + py, cbarW, 1.5);
  }
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(cbX, gy, cbarW, gridH);

  ctx.fillStyle = "#374151";
  ctx.font = `400 11px ${FONT_MONO}`;
  ctx.textAlign = "left";
  ctx.fillText(vMax.toFixed(1), cbX + cbarW + 6, gy + 10);
  ctx.fillText(((vMax + vMin) / 2).toFixed(1), cbX + cbarW + 6, gy + gridH / 2 + 4);
  ctx.fillText(vMin.toFixed(1), cbX + cbarW + 6, gy + gridH);
}

export function downloadTrainingReportPng(input: TrainingReportInput): void {
  const { mapConfig, algorithm, params, qTable, rewards, stepsHistory, epsilonHistory, greedyPath, greedyReached, greedySteps } = input;
  const canvas = document.createElement("canvas");
  canvas.width = 1600;
  canvas.height = 1040;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // Matplotlib super-title
  ctx.fillStyle = "#0f172a";
  ctx.textAlign = "center";
  ctx.font = `700 22px ${FONT_SANS}`;
  ctx.fillText(
    `GridWorld RL Training Report — ${algorithm} on ${mapConfig.label} (${rewards.length} Episodes)`,
    canvas.width / 2,
    40,
  );
  ctx.fillStyle = "#4b5563";
  ctx.font = `400 13px ${FONT_MONO}`;
  ctx.fillText(
    `alpha=${params.alpha.toFixed(2)}  gamma=${params.gamma.toFixed(2)}  eps0=${params.epsilon.toFixed(2)}  decay=${params.decay.toFixed(3)}  slip=${Math.round(params.slipProb * 100)}%  seed=${params.seed}`,
    canvas.width / 2,
    64,
  );

  // 4-panel Matplotlib layout
  drawRewardPlot(ctx, { x: 90, y: 120, w: 660, h: 350 }, rewards);
  drawStepsAndEpsilonPlot(ctx, { x: 855, y: 120, w: 645, h: 350 }, stepsHistory, epsilonHistory);
  drawHeatmapGrid(
    ctx,
    { x: 90, y: 560, w: 670, h: 410 },
    mapConfig,
    qTable,
    greedyPath,
    "Learned State Value V(s) & Optimal Policy",
  );

  // Panel 4: Summary Metrics Card
  const sx = 855;
  const sy = 560;
  const sw = 655;
  const sh = 410;
  ctx.fillStyle = "#f9fafb";
  ctx.strokeStyle = "#111827";
  ctx.lineWidth = 1.4;
  ctx.fillRect(sx, sy, sw, sh);
  ctx.strokeRect(sx, sy, sw, sh);

  ctx.fillStyle = "#111827";
  ctx.font = `700 16px ${FONT_SANS}`;
  ctx.textAlign = "center";
  ctx.fillText("Run Summary & Convergence Diagnostics", sx + sw / 2, sy - 14);

  const tail20 = rewards.slice(-20);
  const mean20 = tail20.length ? tail20.reduce((a, b) => a + b, 0) / tail20.length : 0;
  const bestRew = rewards.length ? Math.max(...rewards) : 0;
  const minRew = rewards.length ? Math.min(...rewards) : 0;
  const finalEps = epsilonHistory.length ? epsilonHistory[epsilonHistory.length - 1] : params.minEpsilon;
  const meanSteps = stepsHistory.length ? stepsHistory.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, stepsHistory.length) : 0;

  const rows: [string, string][] = [
    ["Algorithm", algorithm],
    ["Environment", `${mapConfig.label} (${mapConfig.rows} × ${mapConfig.cols})`],
    ["Episodes Trained", String(rewards.length)],
    ["Last-20 Mean Reward", mean20.toFixed(2)],
    ["Best / Worst Return", `${bestRew.toFixed(2)} / ${minRew.toFixed(2)}`],
    ["Last-20 Mean Steps", meanSteps.toFixed(1)],
    ["Greedy Policy Outcome", greedyReached && greedySteps !== null ? `Converged in ${greedySteps} steps` : "Not converged yet"],
    ["Final Exploration ε", finalEps.toFixed(4)],
    ["Reward Rules", `Goal +${mapConfig.goal_reward} · Step ${mapConfig.step_reward} · Hazard ${mapConfig.hazard_reward}`],
  ];

  ctx.textAlign = "left";
  rows.forEach(([k, v], i) => {
    const ry = sy + 36 + i * 39;
    if (i % 2 === 0) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(sx + 14, ry - 20, sw - 28, 32);
    }
    ctx.fillStyle = "#4b5563";
    ctx.font = `600 13px ${FONT_SANS}`;
    ctx.fillText(k, sx + 28, ry);
    ctx.fillStyle = "#111827";
    ctx.font = `700 13px ${FONT_MONO}`;
    ctx.textAlign = "right";
    ctx.fillText(v, sx + sw - 28, ry);
    ctx.textAlign = "left";
  });

  const slug = `${mapConfig.name}-${algorithm.toLowerCase().replace(/\s+/g, "_")}-${rewards.length}ep-report.png`;
  triggerPngDownload(canvas, slug);
}

export function downloadPolicyHeatmapPng(
  mapConfig: MapConfig,
  algorithm: Algorithm,
  qTable: number[][],
  greedyPath: Coord[],
  episodesCount: number,
): void {
  const canvas = document.createElement("canvas");
  canvas.width = 1040;
  canvas.height = 820;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  drawHeatmapGrid(
    ctx,
    { x: 90, y: 110, w: 860, h: 640 },
    mapConfig,
    qTable,
    greedyPath,
    `${algorithm} — State Value V(s) & Optimal Policy (${mapConfig.label}, ${episodesCount} ep)`,
  );

  const slug = `${mapConfig.name}-${algorithm.toLowerCase().replace(/\s+/g, "_")}-heatmap.png`;
  triggerPngDownload(canvas, slug);
}

export function downloadComparePng(
  mapConfig: MapConfig,
  params: HyperParams,
  entries: BenchmarkEntry[],
): void {
  const canvas = document.createElement("canvas");
  canvas.width = 1400;
  canvas.height = 820;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.fillStyle = "#0f172a";
  ctx.textAlign = "center";
  ctx.font = `700 20px ${FONT_SANS}`;
  ctx.fillText(`Algorithm Comparison — ${mapConfig.label} (${params.episodes} Episodes, Seed ${params.seed})`, 700, 40);

  const box = { x: 100, y: 105, w: 1210, h: 430 };
  drawAxesFrame(ctx, box.x, box.y, box.w, box.h, "20-Episode Moving Average Return", "Episode", "Reward (MA-20)");

  const allVals = entries.flatMap((e) => e.movingAvg);
  const minVal = allVals.length ? Math.min(...allVals) - 2 : -30;
  const maxVal = allVals.length ? Math.max(...allVals) + 2 : 15;
  const span = Math.max(1e-6, maxVal - minVal);
  const nPts = Math.max(2, params.episodes);
  const mapX = (i: number) => box.x + (i / (nPts - 1)) * box.w;
  const mapY = (v: number) => box.y + box.h - ((v - minVal) / span) * box.h;

  const yTicks = computeNiceTicks(minVal, maxVal, 6);
  ctx.font = `400 11px ${FONT_MONO}`;
  for (const tv of yTicks) {
    const ty = mapY(tv);
    ctx.save();
    ctx.strokeStyle = "#e5e7eb";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(box.x, ty);
    ctx.lineTo(box.x + box.w, ty);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#374151";
    ctx.textAlign = "right";
    ctx.fillText(tv.toFixed(1), box.x - 10, ty + 4);
  }

  ctx.textAlign = "center";
  for (let i = 0; i <= 5; i++) {
    const ep = Math.round(1 + ((nPts - 1) * i) / 5);
    ctx.fillStyle = "#374151";
    ctx.fillText(String(ep), box.x + (box.w * i) / 5, box.y + box.h + 18);
  }

  const lineColors: Record<string, string> = {
    "Q-Learning": "#16a34a",
    SARSA: "#dc2626",
    "Double Q": "#0284c7",
  };

  for (const entry of entries) {
    ctx.save();
    ctx.beginPath();
    entry.movingAvg.forEach((v, i) => {
      const px = mapX(i);
      const py = mapY(v);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = lineColors[entry.algorithm] ?? "#111827";
    ctx.lineWidth = 2.8;
    ctx.stroke();
    ctx.restore();
  }

  // Summary strip table underneath
  const ty = 615;
  ctx.fillStyle = "#f9fafb";
  ctx.strokeStyle = "#111827";
  ctx.fillRect(100, ty, 1210, 155);
  ctx.strokeRect(100, ty, 1210, 155);

  const cols = [130, 360, 560, 770, 990, 1180];
  const headers = ["Algorithm", "Mode", "Mean Last 20", "Best Return", "Greedy Steps", "Hazard Hits"];
  ctx.textAlign = "left";
  ctx.fillStyle = "#4b5563";
  ctx.font = `700 12px ${FONT_SANS}`;
  headers.forEach((h, i) => ctx.fillText(h, cols[i], ty + 30));

  entries.forEach((e, idx) => {
    const ry = ty + 68 + idx * 32;
    ctx.fillStyle = lineColors[e.algorithm] ?? "#111827";
    ctx.fillRect(cols[0] - 14, ry - 9, 8, 8);
    ctx.fillStyle = "#111827";
    ctx.font = `700 13px ${FONT_SANS}`;
    ctx.fillText(e.algorithm, cols[0], ry);
    ctx.font = `500 12px ${FONT_MONO}`;
    ctx.fillText(e.typeLabel, cols[1], ry);
    ctx.fillText(e.meanLast20.toFixed(2), cols[2], ry);
    ctx.fillText(e.bestReward.toFixed(2), cols[3], ry);
    ctx.fillText(e.reachedGoal ? `${e.greedySteps} steps` : "Not converged", cols[4], ry);
    ctx.fillText(String(e.hazardHits), cols[5], ry);
  });

  triggerPngDownload(canvas, `${mapConfig.name}-benchmark-comparison.png`);
}
