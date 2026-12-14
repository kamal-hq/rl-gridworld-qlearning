import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  BookOpen,
  ChevronDown,
  CirclePlay,
  Download,
  Eraser,
  Eye,
  Flag,
  Gauge,
  Grid3X3,
  History,
  ImageDown,
  Pause,
  Play,
  RefreshCcw,
  RotateCcw,
  Save,
  ShieldAlert,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Waypoints,
  Zap,
} from "lucide-react";
import { CompareView } from "./components/CompareView";
import { GuideView } from "./components/GuideView";
import { LegalModal, type RlLegalTab } from "./components/LegalModal";
import { TableView } from "./components/TableView";
import { DEFAULT_HYPERPARAMS, PRESET_MAPS } from "./data/presets";
import {
  computeMovingAvg,
  coordKey,
  createAgent,
  exportMapJson,
  greedyRollout,
  GridWorldEnv,
  parseMapJson,
  runBenchmark,
  runOneEpisode,
  SeededRng,
  type AgentInstance,
} from "./rl/engine";
import { downloadPolicyHeatmapPng, downloadTrainingReportPng } from "./rl/plotExport";
import {
  appendRunHistory,
  clearActiveSession,
  clearRunHistory,
  deleteRunHistory,
  loadActiveSession,
  loadRunHistory,
  saveActiveSession,
} from "./rl/storage";
import type {
  ActiveSessionSnapshot,
  Algorithm,
  ArrowStyle,
  BenchmarkEntry,
  CellKind,
  Coord,
  HeatmapMode,
  HyperParams,
  MapConfig,
  SavedRun,
  Tool,
} from "./types/rl";

const toolIcons = {
  Inspect: Eye,
  Wall: Square,
  Hazard: ShieldAlert,
  Portal: Waypoints,
  Start: CirclePlay,
  Goal: Flag,
  Erase: Eraser,
};
const tools = Object.keys(toolIcons) as Tool[];

// Action indices: 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT
const ARROW_GLYPH: Record<number, string> = { 0: "↑", 1: "↓", 2: "→", 3: "←" };
const QUIVER_ROT: Record<number, number> = { 0: -90, 1: 90, 2: 0, 3: 180 };

function LiveSparkline({ rewards }: { rewards: number[] }) {
  const moving = useMemo(() => computeMovingAvg(rewards, 20), [rewards]);
  if (rewards.length === 0) {
    return (
      <svg className="chart-svg" viewBox="0 0 100 44" preserveAspectRatio="none" aria-label="Empty reward curve">
        <path d="M0 41H100 M0 22H100 M25 0V44 M50 0V44 M75 0V44" className="chart-grid" />
      </svg>
    );
  }
  const minVal = Math.min(...rewards, -10);
  const maxVal = Math.max(...rewards, 10);
  const span = Math.max(1, maxVal - minVal);
  const toPts = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = arr.length > 1 ? (i / (arr.length - 1)) * 100 : 50;
        const y = 41 - ((v - minVal) / span) * 37;
        return `${x.toFixed(2)},${y.toFixed(2)}`;
      })
      .join(" ");

  const avgPts = toPts(moving);
  return (
    <svg className="chart-svg" viewBox="0 0 100 44" preserveAspectRatio="none" aria-label="Live reward curve">
      <defs>
        <linearGradient id="live-fill" x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#d9ff43" stopOpacity=".26" />
          <stop offset="1" stopColor="#d9ff43" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d="M0 41H100 M0 22H100 M25 0V44 M50 0V44 M75 0V44" className="chart-grid" />
      <polyline points={toPts(rewards)} className="chart-raw" />
      <polygon points={`0,44 ${avgPts} 100,44`} fill="url(#live-fill)" />
      <polyline points={avgPts} fill="none" stroke="#d9ff43" strokeWidth="1.8" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

function SliderRow({
  label,
  symbol,
  value,
  min,
  max,
  step,
  suffix,
  onChange,
}: {
  label: string;
  symbol?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  suffix?: string;
  onChange: (v: number) => void;
}) {
  const pct = ((value - min) / Math.max(1e-6, max - min)) * 100;
  return (
    <label className="slider-row">
      <span>
        {label} {symbol && <i>{symbol}</i>}
      </span>
      <strong>
        {suffix ? `${Math.round(value * 100)}${suffix}` : step < 0.01 ? value.toFixed(3) : value.toFixed(2)}
      </strong>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ background: `linear-gradient(90deg, var(--lime) ${pct}%, #292d2a ${pct}%)` }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}

function heatmapColor(mode: HeatmapMode, norm: number): string | undefined {
  const t = Math.max(0, Math.min(1, norm));
  if (mode === "off") return "#0d1110";
  if (mode === "plasma") {
    const r = Math.round(28 + t * 205);
    const g = Math.round(14 + Math.pow(t, 1.4) * 125);
    const b = Math.round(92 + (1 - Math.abs(t - 0.5) * 2) * 85);
    return `rgb(${r}, ${g}, ${b})`;
  }
  return undefined; // viridis-style default uses --value in CSS
}

export default function App() {
  const initialSessionRef = useRef<ActiveSessionSnapshot | null | undefined>(undefined);
  if (initialSessionRef.current === undefined) {
    initialSessionRef.current = loadActiveSession();
  }
  const initialSession = initialSessionRef.current;

  const [tab, setTab] = useState<"Playground" | "Compare" | "Q-Table & Math" | "Guide & Docs">("Playground");
  const [presetIndex, setPresetIndex] = useState<number>(() => initialSession?.presetIndex ?? 1);
  const [mapConfig, setMapConfig] = useState<MapConfig>(() => initialSession?.mapConfig ?? PRESET_MAPS[1]);
  const [algorithm, setAlgorithm] = useState<Algorithm>(() => initialSession?.algorithm ?? "Q-Learning");
  const [params, setParams] = useState<HyperParams>(
    () => initialSession?.params ?? { ...DEFAULT_HYPERPARAMS, episodes: PRESET_MAPS[1].episodes },
  );
  const [targetEpisodes, setTargetEpisodes] = useState<number>(
    () => initialSession?.targetEpisodes ?? initialSession?.params.episodes ?? PRESET_MAPS[1].episodes,
  );
  const [tool, setTool] = useState<Tool>("Inspect");
  const [portalDraft, setPortalDraft] = useState<Coord | null>(null);
  const [selectedState, setSelectedState] = useState<number>(0);

  const [arrowStyle, setArrowStyle] = useState<ArrowStyle>("arrows");
  const [heatmapMode, setHeatmapMode] = useState<HeatmapMode>("viridis");
  const [showValues, setShowValues] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(12);

  const [running, setRunning] = useState<boolean>(false);
  const [rewards, setRewards] = useState<number[]>(() => initialSession?.rewards ?? []);
  const [stepsHistory, setStepsHistory] = useState<number[]>(() => initialSession?.stepsHistory ?? []);
  const [epsilonHistory, setEpsilonHistory] = useState<number[]>(() => initialSession?.epsilonHistory ?? []);
  const [qTable, setQTable] = useState<number[][]>(() => {
    const cfg = initialSession?.mapConfig ?? PRESET_MAPS[1];
    return Array.from({ length: cfg.rows * cfg.cols }, () => [0, 0, 0, 0]);
  });
  const [epsilonNow, setEpsilonNow] = useState<number>(
    () => initialSession?.qSnapshot.epsilon ?? DEFAULT_HYPERPARAMS.epsilon,
  );
  const [greedyPath, setGreedyPath] = useState<Coord[]>([]);
  const [greedyReached, setGreedyReached] = useState<boolean>(false);
  const [greedySteps, setGreedySteps] = useState<number | null>(null);
  const [agentStepPos, setAgentStepPos] = useState<Coord | null>(null);
  const [watching, setWatching] = useState<boolean>(false);

  const [runHistory, setRunHistory] = useState<SavedRun[]>(() => loadRunHistory());
  const [benchmarkEntries, setBenchmarkEntries] = useState<BenchmarkEntry[]>([]);
  const [legalTab, setLegalTab] = useState<RlLegalTab | null>(null);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const simRef = useRef<{ env: GridWorldEnv; agent: AgentInstance } | null>(null);
  const skipNextRebuildRef = useRef<boolean>(Boolean(initialSession));
  const lastArchivedEpRef = useRef<number>(initialSession?.rewards.length ?? 0);

  const notify = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 3000);
    return () => window.clearTimeout(t);
  }, [toast]);

  const reachable = useMemo(() => {
    const env = new GridWorldEnv(mapConfig, params.slipProb, params.seed);
    return env.isGoalReachable();
  }, [mapConfig, params.slipProb, params.seed]);

  const persistActiveSession = useCallback(
    (nextRewards: number[], nextSteps: number[], nextEps: number[], nextTarget: number) => {
      const sim = simRef.current;
      if (!sim) return;
      saveActiveSession({
        presetIndex,
        mapConfig,
        algorithm,
        params,
        targetEpisodes: nextTarget,
        rewards: nextRewards,
        stepsHistory: nextSteps,
        epsilonHistory: nextEps,
        qSnapshot: sim.agent.getSnapshot(),
      });
    },
    [presetIndex, mapConfig, algorithm, params],
  );

  const archiveCurrentRun = useCallback(
    (
      overrideRewards?: number[],
      overrideSteps?: number[],
      overrideEps?: number[],
      silent = false,
    ): SavedRun | null => {
      const sim = simRef.current;
      const rewList = overrideRewards ?? rewards;
      if (!sim || rewList.length === 0) return null;

      const tail = rewList.slice(-20);
      const mean20 = tail.length ? tail.reduce((a, b) => a + b, 0) / tail.length : 0;
      const rollout = greedyRollout(sim.env, sim.agent);
      const entry: SavedRun = {
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        createdAt: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
        mapLabel: mapConfig.label,
        algorithm,
        episodes: rewList.length,
        meanLast20: mean20,
        bestReward: Math.max(...rewList),
        greedyReached: rollout.reachedGoal,
        greedySteps: rollout.reachedGoal ? rollout.steps : null,
        mapConfig,
        params,
        qSnapshot: sim.agent.getSnapshot(),
        rewards: [...rewList],
        stepsHistory: [...(overrideSteps ?? stepsHistory)],
        epsilonHistory: [...(overrideEps ?? epsilonHistory)],
      };
      const updated = appendRunHistory(entry);
      setRunHistory(updated);
      lastArchivedEpRef.current = rewList.length;
      if (!silent) notify(`Saved run (${rewList.length} ep) to browser history.`);
      return entry;
    },
    [rewards, stepsHistory, epsilonHistory, mapConfig, algorithm, params, notify],
  );

  const rebuildSimulation = useCallback(() => {
    const env = new GridWorldEnv(mapConfig, params.slipProb, params.seed);
    const rng = new SeededRng(params.seed);
    const agent = createAgent(algorithm, env.nStates, params, rng);
    simRef.current = { env, agent };
    lastArchivedEpRef.current = 0;
    setRunning(false);
    setWatching(false);
    setAgentStepPos(null);
    setTargetEpisodes(params.episodes);
    setRewards([]);
    setStepsHistory([]);
    setEpsilonHistory([]);
    setQTable(agent.getQ());
    setEpsilonNow(agent.epsilon);
    setGreedyPath([]);
    setGreedyReached(false);
    setGreedySteps(null);
    saveActiveSession({
      presetIndex,
      mapConfig,
      algorithm,
      params,
      targetEpisodes: params.episodes,
      rewards: [],
      stepsHistory: [],
      epsilonHistory: [],
      qSnapshot: agent.getSnapshot(),
    });
  }, [algorithm, mapConfig, params, presetIndex]);

  useEffect(() => {
    if (skipNextRebuildRef.current) {
      skipNextRebuildRef.current = false;
      const saved = initialSessionRef.current;
      const env = new GridWorldEnv(mapConfig, params.slipProb, params.seed);
      const rng = new SeededRng(params.seed);
      const agent = createAgent(algorithm, env.nStates, params, rng);
      if (saved && saved.qSnapshot) {
        agent.loadSnapshot(saved.qSnapshot);
      }
      simRef.current = { env, agent };
      setQTable(agent.getQ());
      setEpsilonNow(agent.epsilon);
      const rollout = greedyRollout(env, agent);
      setGreedyPath(rollout.reachedGoal ? rollout.path : []);
      setGreedyReached(rollout.reachedGoal);
      setGreedySteps(rollout.reachedGoal ? rollout.steps : null);
      setSelectedState((prev) => Math.min(prev, mapConfig.rows * mapConfig.cols - 1));
      initialSessionRef.current = null;
      return;
    }
    rebuildSimulation();
    setSelectedState((prev) => Math.min(prev, mapConfig.rows * mapConfig.cols - 1));
  }, [rebuildSimulation, algorithm, mapConfig, params]);

  const stepEpisodes = useCallback(
    (count: number) => {
      if (!reachable) {
        setRunning(false);
        notify("Goal is unreachable from Start.", "err");
        return;
      }
      const sim = simRef.current;
      if (!sim) return;
      const addedRew: number[] = [];
      const addedSteps: number[] = [];
      const addedEps: number[] = [];
      for (let i = 0; i < count; i++) {
        const res = runOneEpisode(sim.env, sim.agent);
        addedRew.push(res.reward);
        addedSteps.push(res.steps);
        addedEps.push(sim.agent.epsilon);
      }
      const nextRew = [...rewards, ...addedRew];
      const nextSteps = [...stepsHistory, ...addedSteps];
      const nextEps = [...epsilonHistory, ...addedEps];

      setRewards(nextRew);
      setStepsHistory(nextSteps);
      setEpsilonHistory(nextEps);
      setQTable(sim.agent.getQ());
      setEpsilonNow(sim.agent.epsilon);
      const rollout = greedyRollout(sim.env, sim.agent);
      setGreedyPath(rollout.reachedGoal ? rollout.path : []);
      setGreedyReached(rollout.reachedGoal);
      setGreedySteps(rollout.reachedGoal ? rollout.steps : null);

      const effectiveTarget = Math.max(targetEpisodes, nextRew.length >= targetEpisodes && !running ? nextRew.length : targetEpisodes);
      if (nextRew.length >= targetEpisodes && running) {
        setRunning(false);
        if (lastArchivedEpRef.current !== nextRew.length) {
          archiveCurrentRun(nextRew, nextSteps, nextEps, true);
          notify(`Completed ${nextRew.length} episodes — progress saved locally.`);
        }
      }
      persistActiveSession(nextRew, nextSteps, nextEps, effectiveTarget);
    },
    [
      reachable,
      notify,
      rewards,
      stepsHistory,
      epsilonHistory,
      targetEpisodes,
      running,
      archiveCurrentRun,
      persistActiveSession,
    ],
  );

  useEffect(() => {
    if (!running) return;
    if (rewards.length >= targetEpisodes) {
      setRunning(false);
      return;
    }
    const batch = speed >= 25 ? 5 : speed >= 12 ? 2 : 1;
    const delayMs = Math.max(25, Math.round(360 / speed));
    const id = window.setInterval(() => {
      stepEpisodes(batch);
    }, delayMs);
    return () => window.clearInterval(id);
  }, [running, speed, rewards.length, targetEpisodes, stepEpisodes]);

  // Watch Optimal Path animation
  useEffect(() => {
    if (!watching) return;
    const sim = simRef.current;
    if (!sim) return;
    const rollout = greedyRollout(sim.env, sim.agent);
    if (!rollout.reachedGoal || rollout.path.length === 0) {
      setWatching(false);
      notify("Train more episodes before watching the optimal policy.", "err");
      return;
    }
    setGreedyPath(rollout.path);
    let idx = 0;
    setAgentStepPos(rollout.path[0]);
    const timer = window.setInterval(() => {
      idx++;
      if (idx >= rollout.path.length) {
        window.clearInterval(timer);
        setWatching(false);
        return;
      }
      setAgentStepPos(rollout.path[idx]);
    }, 220);
    return () => window.clearInterval(timer);
  }, [watching, notify]);

  const triggerBenchmark = useCallback(() => {
    if (!reachable) {
      notify("Cannot benchmark an unreachable map.", "err");
      return;
    }
    const results = runBenchmark(mapConfig, params);
    setBenchmarkEntries(results);
  }, [mapConfig, params, reachable, notify]);

  useEffect(() => {
    if (tab === "Compare" && reachable) {
      triggerBenchmark();
    }
  }, [tab, reachable, triggerBenchmark]);

  const selectPreset = (index: number) => {
    const p = PRESET_MAPS[index];
    setPresetIndex(index);
    setMapConfig(p);
    setPortalDraft(null);
    setParams((prev) => ({ ...prev, episodes: p.episodes, slipProb: p.slip_prob }));
  };

  const handleContinueOrTrain = () => {
    if (!reachable) return;
    if (!running && rewards.length >= targetEpisodes) {
      const nextTarget = rewards.length + params.episodes;
      setTargetEpisodes(nextTarget);
      setRunning(true);
      notify(`Continuing Q-learning on existing Q-table for +${params.episodes} episodes.`);
    } else {
      setRunning((r) => !r);
    }
  };

  const handleRetrainFresh = () => {
    if (rewards.length > 0 && lastArchivedEpRef.current !== rewards.length) {
      archiveCurrentRun(undefined, undefined, undefined, true);
    }
    rebuildSimulation();
    notify("Previous run archived. Fresh Q-table ready.");
  };

  const handleResumeRun = (run: SavedRun) => {
    skipNextRebuildRef.current = true;
    const matchIdx = PRESET_MAPS.findIndex((p) => p.name === run.mapConfig.name);
    initialSessionRef.current = {
      presetIndex: matchIdx,
      mapConfig: run.mapConfig,
      algorithm: run.algorithm,
      params: run.params,
      targetEpisodes: run.episodes,
      rewards: run.rewards,
      stepsHistory: run.stepsHistory,
      epsilonHistory: run.epsilonHistory,
      qSnapshot: run.qSnapshot,
    };
    setPresetIndex(matchIdx);
    setMapConfig(run.mapConfig);
    setAlgorithm(run.algorithm);
    setParams(run.params);
    setTargetEpisodes(run.episodes);
    setRewards(run.rewards);
    setStepsHistory(run.stepsHistory);
    setEpsilonHistory(run.epsilonHistory);
    lastArchivedEpRef.current = run.episodes;
    saveActiveSession(initialSessionRef.current);
    notify(`Restored ${run.algorithm} on ${run.mapLabel} (${run.episodes} ep).`);
  };

  const handleDownloadCurrentReportPng = () => {
    if (rewards.length === 0) return;
    downloadTrainingReportPng({
      mapConfig,
      algorithm,
      params,
      qTable,
      rewards,
      stepsHistory,
      epsilonHistory,
      greedyPath,
      greedyReached,
      greedySteps,
    });
    notify("Downloaded Matplotlib training report PNG.");
  };

  const handleDownloadSavedRunPng = (run: SavedRun) => {
    const env = new GridWorldEnv(run.mapConfig, run.params.slipProb, run.params.seed);
    const agent = createAgent(run.algorithm, env.nStates, run.params, new SeededRng(run.params.seed));
    agent.loadSnapshot(run.qSnapshot);
    const rollout = greedyRollout(env, agent);
    downloadTrainingReportPng({
      mapConfig: run.mapConfig,
      algorithm: run.algorithm,
      params: run.params,
      qTable: agent.getQ(),
      rewards: run.rewards,
      stepsHistory: run.stepsHistory,
      epsilonHistory: run.epsilonHistory,
      greedyPath: rollout.reachedGoal ? rollout.path : [],
      greedyReached: rollout.reachedGoal,
      greedySteps: rollout.reachedGoal ? rollout.steps : null,
    });
    notify("Downloaded Matplotlib report PNG for saved run.");
  };

  const changeGridSize = (rows: number, cols: number) => {
    const fresh: MapConfig = {
      name: `custom_${rows}x${cols}`,
      label: `Custom ${rows}×${cols}`,
      description: "Custom painted environment",
      rows,
      cols,
      start: [0, 0],
      goal: [rows - 1, cols - 1],
      obstacles: [],
      hazards: [],
      hazard_reward: -20,
      hazard_terminal: true,
      portals: [],
      step_reward: -1,
      goal_reward: 10,
      slip_prob: params.slipProb,
      episodes: params.episodes,
    };
    setPresetIndex(-1);
    setPortalDraft(null);
    setMapConfig(fresh);
  };

  const handleCellClick = (r: number, c: number) => {
    const stateIdx = r * mapConfig.cols + c;
    setSelectedState(stateIdx);
    if (tool === "Inspect") return;

    const targetKey = coordKey(r, c);
    const startKey = coordKey(mapConfig.start[0], mapConfig.start[1]);
    const goalKey = coordKey(mapConfig.goal[0], mapConfig.goal[1]);

    if (tool === "Portal") {
      if (!portalDraft) {
        if (targetKey === startKey || targetKey === goalKey) {
          notify("Portal source cannot sit on Start or Goal.", "err");
          return;
        }
        setPortalDraft([r, c]);
        notify(`Portal source set at (${r}, ${c}). Click destination cell.`);
        return;
      }
      if (portalDraft[0] === r && portalDraft[1] === c) {
        setPortalDraft(null);
        notify("Portal placement cancelled.");
        return;
      }
      const nextObstacles = mapConfig.obstacles.filter(
        ([or, oc]) => coordKey(or, oc) !== coordKey(portalDraft[0], portalDraft[1]) && coordKey(or, oc) !== targetKey,
      );
      const nextPortals = mapConfig.portals.filter((p) => coordKey(p.from[0], p.from[1]) !== coordKey(portalDraft[0], portalDraft[1]));
      nextPortals.push({ from: portalDraft, to: [r, c], reward: 3.0 });
      setMapConfig({ ...mapConfig, obstacles: nextObstacles, portals: nextPortals });
      setPortalDraft(null);
      notify(`Portal created (${portalDraft[0]},${portalDraft[1]}) → (${r},${c})`);
      return;
    }

    const withoutCoord = (list: Coord[]) => list.filter(([lr, lc]) => coordKey(lr, lc) !== targetKey);

    if (tool === "Start") {
      if (targetKey === goalKey) return;
      setMapConfig({
        ...mapConfig,
        start: [r, c],
        obstacles: withoutCoord(mapConfig.obstacles),
        hazards: withoutCoord(mapConfig.hazards),
      });
      return;
    }

    if (tool === "Goal") {
      if (targetKey === startKey) return;
      setMapConfig({
        ...mapConfig,
        goal: [r, c],
        obstacles: withoutCoord(mapConfig.obstacles),
        hazards: withoutCoord(mapConfig.hazards),
      });
      return;
    }

    if (targetKey === startKey || targetKey === goalKey) return;

    if (tool === "Erase") {
      setMapConfig({
        ...mapConfig,
        obstacles: withoutCoord(mapConfig.obstacles),
        hazards: withoutCoord(mapConfig.hazards),
        portals: mapConfig.portals.filter((p) => coordKey(p.from[0], p.from[1]) !== targetKey),
      });
      return;
    }

    if (tool === "Wall") {
      const hasWall = mapConfig.obstacles.some(([or, oc]) => coordKey(or, oc) === targetKey);
      setMapConfig({
        ...mapConfig,
        obstacles: hasWall ? withoutCoord(mapConfig.obstacles) : [...mapConfig.obstacles, [r, c]],
        hazards: withoutCoord(mapConfig.hazards),
        portals: mapConfig.portals.filter((p) => coordKey(p.from[0], p.from[1]) !== targetKey),
      });
      return;
    }

    if (tool === "Hazard") {
      const hasHaz = mapConfig.hazards.some(([hr, hc]) => coordKey(hr, hc) === targetKey);
      setMapConfig({
        ...mapConfig,
        hazards: hasHaz ? withoutCoord(mapConfig.hazards) : [...mapConfig.hazards, [r, c]],
        obstacles: withoutCoord(mapConfig.obstacles),
        portals: mapConfig.portals.filter((p) => coordKey(p.from[0], p.from[1]) !== targetKey),
      });
    }
  };

  const handleExportMap = () => {
    const json = exportMapJson({ ...mapConfig, slip_prob: params.slipProb, episodes: params.episodes });
    const blob = new Blob([json], { type: "application/json;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${mapConfig.name}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    notify(`Exported ${mapConfig.name}.json`);
  };

  const handleImportMap = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > 512 * 1024) {
      notify("Map JSON file must be under 512 KB.", "err");
      return;
    }
    try {
      const text = await file.text();
      const imported = parseMapJson(text);
      setPresetIndex(-1);
      setMapConfig(imported);
      setParams((prev) => ({ ...prev, episodes: imported.episodes, slipProb: imported.slip_prob }));
      notify(`Imported map "${imported.label}"`);
    } catch (err) {
      notify(err instanceof Error ? err.message : "Invalid map JSON", "err");
    }
  };

  const obstacleSet = useMemo(() => new Set(mapConfig.obstacles.map(([r, c]) => coordKey(r, c))), [mapConfig.obstacles]);
  const hazardSet = useMemo(() => new Set(mapConfig.hazards.map(([r, c]) => coordKey(r, c))), [mapConfig.hazards]);
  const portalMap = useMemo(
    () => new Map(mapConfig.portals.map((p) => [coordKey(p.from[0], p.from[1]), p])),
    [mapConfig.portals],
  );
  const greedySet = useMemo(() => new Set(greedyPath.map(([r, c]) => coordKey(r, c))), [greedyPath]);
  const startKey = coordKey(mapConfig.start[0], mapConfig.start[1]);
  const goalKey = coordKey(mapConfig.goal[0], mapConfig.goal[1]);

  const values = useMemo(() => qTable.map((row) => Math.max(...row)), [qTable]);
  const maxVal = Math.max(...values, 1);
  const minVal = Math.min(...values, 0);
  const valSpan = Math.max(1e-6, maxVal - minVal);

  const inspectR = Math.floor(selectedState / mapConfig.cols);
  const inspectC = selectedState % mapConfig.cols;
  const inspectKey = coordKey(inspectR, inspectC);
  const inspectKind: CellKind =
    inspectKey === startKey
      ? "start"
      : inspectKey === goalKey
        ? "goal"
        : obstacleSet.has(inspectKey)
          ? "wall"
          : hazardSet.has(inspectKey)
            ? "hazard"
            : portalMap.has(inspectKey)
              ? "portal"
              : "empty";

  const inspectQ = qTable[selectedState] ?? [0, 0, 0, 0];
  const inspectV = Math.max(...inspectQ);
  // Display order in inspector: UP (0), RIGHT (2), DOWN (1), LEFT (3)
  const inspectorSlots = [
    { label: "UP", idx: 0, icon: <ArrowUp /> },
    { label: "RIGHT", idx: 2, icon: <ArrowRight /> },
    { label: "DOWN", idx: 1, icon: <ArrowDown /> },
    { label: "LEFT", idx: 3, icon: <ArrowLeft /> },
  ];

  const lastReward = rewards.length > 0 ? rewards[rewards.length - 1] : null;
  const tail20 = rewards.slice(-20);
  const meanLast20 = tail20.length > 0 ? tail20.reduce((a, b) => a + b, 0) / tail20.length : null;

  return (
    <main className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept="application/json,.json"
        style={{ display: "none" }}
        onChange={(e) => void handleImportMap(e)}
      />

      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">
            <Grid3X3 size={16} />
          </div>
          <div>
            <strong>GRIDWORLD</strong>
            <span>RL STUDIO / 02</span>
          </div>
        </div>

        <nav className="tabs">
          {(["Playground", "Compare", "Q-Table & Math", "Guide & Docs"] as const).map((item, i) => (
            <button
              type="button"
              className={tab === item ? "active" : ""}
              key={item}
              onClick={() => setTab(item)}
            >
              <span>0{i + 1}</span>
              {item === "Guide & Docs" && <BookOpen size={13} />}
              {item}
            </button>
          ))}
        </nav>

        <div className="header-actions">
          <span className={`badge ${reachable ? "good" : "red"}`}>
            <span className="pulse" /> {reachable ? "SYSTEM READY" : "BLOCKED"}
          </span>
          <button type="button" title="Import map JSON" onClick={() => fileInputRef.current?.click()}>
            <Upload size={15} />
            <span>Import</span>
          </button>
          <button type="button" title="Export map JSON" onClick={handleExportMap}>
            <Download size={15} />
            <span>Export</span>
          </button>
          <button type="button" className="icon-button" title="Reset Q-table and playback" onClick={rebuildSimulation}>
            <RotateCcw size={15} />
          </button>
        </div>
      </header>

      {tab === "Playground" && (
        <div className="workspace">
          <section className="stage">
            <div className="section-head">
              <div>
                <span className="eyebrow">
                  ENVIRONMENT / {presetIndex >= 0 ? String(presetIndex + 1).padStart(2, "0") : "CUSTOM"}
                </span>
                <h1>{mapConfig.label}</h1>
              </div>
              <div className="head-meta">
                <select
                  className="size-select"
                  aria-label="Grid dimensions"
                  value={`${mapConfig.rows}x${mapConfig.cols}`}
                  onChange={(e) => {
                    const [r, c] = e.target.value.split("x").map(Number);
                    changeGridSize(r, c);
                  }}
                >
                  <option value="5x5">5 × 5</option>
                  <option value="6x6">6 × 6</option>
                  <option value="8x8">8 × 8</option>
                  <option value="5x10">5 × 10</option>
                </select>
                <span className={`badge ${reachable ? "good" : "red"}`}>
                  <span className="status-dot" /> {reachable ? "GOAL REACHABLE" : "UNREACHABLE GOAL"}
                </span>
              </div>
            </div>

            <div className="tool-rail">
              <div className="tools">
                {tools.map((t) => {
                  const Icon = toolIcons[t];
                  return (
                    <button
                      type="button"
                      key={t}
                      onClick={() => {
                        setTool(t);
                        if (t !== "Portal") setPortalDraft(null);
                      }}
                      className={tool === t ? "active" : ""}
                    >
                      <Icon size={14} />
                      <span>{t}</span>
                    </button>
                  );
                })}
                <button
                  type="button"
                  title="Clear obstacles, hazards, and portals"
                  onClick={() => {
                    setPortalDraft(null);
                    setMapConfig({ ...mapConfig, obstacles: [], hazards: [], portals: [] });
                    notify("Cleared obstacles, hazards, and portals");
                  }}
                >
                  <Trash2 size={14} />
                  <span>Clear</span>
                </button>
              </div>
              <div className="view-switches">
                <button
                  type="button"
                  className={arrowStyle === "arrows" ? "active" : ""}
                  onClick={() => setArrowStyle((s) => (s === "arrows" ? "quiver" : "arrows"))}
                  title="Toggle Arrows vs Quiver vectors"
                >
                  <ArrowUp size={13} /> {arrowStyle === "arrows" ? "Arrows" : "Quiver"}
                </button>
                <button
                  type="button"
                  className={heatmapMode !== "off" ? "active" : ""}
                  onClick={() =>
                    setHeatmapMode((m) => (m === "viridis" ? "plasma" : m === "plasma" ? "off" : "viridis"))
                  }
                  title="Cycle heatmap colormap (Viridis / Plasma / Off)"
                >
                  <Sparkles size={13} /> {heatmapMode === "viridis" ? "Viridis" : heatmapMode === "plasma" ? "Plasma" : "No Heat"}
                </button>
                <button
                  type="button"
                  className={showValues ? "active" : ""}
                  onClick={() => setShowValues((v) => !v)}
                  title="Toggle V(s) numbers"
                >
                  V(s)
                </button>
              </div>
            </div>

            <div className="canvas-wrap">
              <div className="axis axis-y">
                <span>Y</span>
              </div>
              <div
                className="grid-world"
                style={{
                  gridTemplateColumns: `repeat(${mapConfig.cols}, 1fr)`,
                  "--cols": mapConfig.cols,
                  aspectRatio: `${mapConfig.cols} / ${mapConfig.rows}`,
                } as React.CSSProperties}
              >
                {Array.from({ length: mapConfig.rows * mapConfig.cols }, (_, idx) => {
                  const r = Math.floor(idx / mapConfig.cols);
                  const c = idx % mapConfig.cols;
                  const key = coordKey(r, c);
                  const kind: CellKind =
                    key === startKey
                      ? "start"
                      : key === goalKey
                        ? "goal"
                        : obstacleSet.has(key)
                          ? "wall"
                          : hazardSet.has(key)
                            ? "hazard"
                            : portalMap.has(key)
                              ? "portal"
                              : "empty";

                  const v = values[idx] ?? 0;
                  const norm = (v - minVal) / valSpan;
                  const bestAction = qTable[idx] ? qTable[idx].indexOf(Math.max(...qTable[idx])) : 0;
                  const hasLearned = qTable[idx] ? qTable[idx].some((x) => Math.abs(x) > 1e-6) : false;
                  const onGreedy = greedySet.has(key);
                  const isAgentHere = agentStepPos?.[0] === r && agentStepPos?.[1] === c;
                  const isPortalDraft = portalDraft?.[0] === r && portalDraft?.[1] === c;
                  const heatBg = kind === "empty" ? heatmapColor(heatmapMode, norm) : undefined;
                  const portal = portalMap.get(key);

                  return (
                    <button
                      type="button"
                      key={idx}
                      className={`grid-cell ${kind} ${idx === selectedState ? "selected" : ""} ${onGreedy ? "on-path" : ""} ${isPortalDraft ? "portal-draft" : ""}`}
                      onClick={() => handleCellClick(r, c)}
                      style={{
                        ...(heatBg ? { background: heatBg } : { "--value": Math.max(0.06, norm) }),
                      } as React.CSSProperties}
                    >
                      <span className="cell-index">
                        {r},{c}
                      </span>

                      {kind === "empty" && (
                        <>
                          {hasLearned ? (
                            arrowStyle === "arrows" ? (
                              <span className="policy-arrow">{ARROW_GLYPH[bestAction]}</span>
                            ) : (
                              <span
                                className="quiver-arrow"
                                style={{ transform: `rotate(${QUIVER_ROT[bestAction]}deg)` }}
                              >
                                ➔
                              </span>
                            )
                          ) : (
                            <span className="policy-idle">·</span>
                          )}
                          {showValues && <span className="cell-value">{v.toFixed(1)}</span>}
                        </>
                      )}

                      {kind === "start" && <span className="cell-badge start-badge">S</span>}
                      {kind === "goal" && (
                        <span className="cell-badge goal-badge">
                          G <small>+{mapConfig.goal_reward}</small>
                        </span>
                      )}
                      {kind === "wall" && <span className="wall-mark">×</span>}
                      {kind === "hazard" && (
                        <span className="cell-badge hazard-badge">
                          ! <small>{mapConfig.hazard_reward}</small>
                        </span>
                      )}
                      {kind === "portal" && portal && (
                        <span className="cell-badge portal-badge">
                          P <small>+{portal.reward}</small>
                        </span>
                      )}

                      {isAgentHere && <span className="agent-token" aria-label="Agent position" />}
                    </button>
                  );
                })}

                {mapConfig.portals.length > 0 && (
                  <svg className="portal-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                    <defs>
                      <marker id="portal-head" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto">
                        <polygon points="0 0, 5 2.5, 0 5" fill="#fde047" />
                      </marker>
                    </defs>
                    {mapConfig.portals.map((p, idx) => {
                      const x1 = ((p.from[1] + 0.5) / mapConfig.cols) * 100;
                      const y1 = ((p.from[0] + 0.5) / mapConfig.rows) * 100;
                      const x2 = ((p.to[1] + 0.5) / mapConfig.cols) * 100;
                      const y2 = ((p.to[0] + 0.5) / mapConfig.rows) * 100;
                      return (
                        <line
                          key={idx}
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke="#fde047"
                          strokeWidth="0.7"
                          strokeDasharray="2 1.2"
                          markerEnd="url(#portal-head)"
                        />
                      );
                    })}
                  </svg>
                )}
              </div>
              <div className="axis axis-x">
                <span>X</span>
              </div>
              <div className="canvas-corner top-left" />
              <div className="canvas-corner top-right" />
              <div className="canvas-corner bottom-left" />
              <div className="canvas-corner bottom-right" />
            </div>

            <div className="inspector">
              <div className="inspector-title">
                <span className="coord">
                  {inspectR}:{inspectC}
                </span>
                <div>
                  <b>CELL INSPECTOR</b>
                  <small>
                    {inspectKind.toUpperCase()} STATE · INDEX {selectedState}
                  </small>
                </div>
              </div>
              {inspectorSlots.map(({ label, idx, icon }) => {
                const val = inspectQ[idx] ?? 0;
                const isBest = Math.abs(val - inspectV) < 1e-9 && inspectQ.some((x) => Math.abs(x) > 1e-6);
                return (
                  <div className={isBest ? "q-value best" : "q-value"} key={label}>
                    <span>Q({label})</span>
                    <b>{val.toFixed(3)}</b>
                    {icon}
                  </div>
                );
              })}
              <div className="state-value">
                <span>V(s)</span>
                <strong>{inspectV.toFixed(3)}</strong>
              </div>
            </div>

            <div className="playback">
              <div className="primary-controls">
                <button
                  type="button"
                  className="train"
                  disabled={!reachable}
                  onClick={handleContinueOrTrain}
                >
                  {running ? <Pause size={16} /> : <Play size={16} />}{" "}
                  {running
                    ? "PAUSE"
                    : rewards.length >= targetEpisodes && rewards.length > 0
                      ? `CONTINUE +${params.episodes}`
                      : "TRAIN"}
                </button>
                <button type="button" disabled={running || !reachable} onClick={() => stepEpisodes(1)}>
                  STEP +1
                </button>
                <button type="button" disabled={running || !reachable} onClick={() => stepEpisodes(100)}>
                  FAST +100
                </button>
                <button
                  type="button"
                  disabled={running || watching || !reachable}
                  onClick={() => setWatching(true)}
                >
                  <Waypoints size={15} /> {watching ? "WATCHING..." : "WATCH POLICY"}
                </button>
                <label className="speed-control" title="Live training speed">
                  <span>{speed}×</span>
                  <input
                    type="range"
                    min={1}
                    max={50}
                    step={1}
                    value={speed}
                    onChange={(e) => setSpeed(Number(e.target.value))}
                  />
                </label>
                <button
                  type="button"
                  className="reset"
                  title="Archive current run (if trained) and start fresh"
                  onClick={handleRetrainFresh}
                >
                  <RefreshCcw size={14} /> RETRAIN FRESH
                </button>
              </div>
              <div className="metrics">
                <div>
                  <span>EPISODE</span>
                  <strong>
                    {rewards.length} / {targetEpisodes}
                  </strong>
                </div>
                <div>
                  <span>EPSILON ε</span>
                  <strong>{epsilonNow.toFixed(3)}</strong>
                </div>
                <div>
                  <span>LAST REWARD</span>
                  <strong className={lastReward !== null && lastReward >= 0 ? "positive" : ""}>
                    {lastReward !== null ? lastReward.toFixed(2) : "—"}
                  </strong>
                </div>
                <div>
                  <span>MEAN / 20</span>
                  <strong>{meanLast20 !== null ? meanLast20.toFixed(2) : "—"}</strong>
                </div>
                <div>
                  <span>GREEDY STEPS</span>
                  <strong>{greedyReached && greedySteps !== null ? greedySteps : "Not converged"}</strong>
                </div>
              </div>
            </div>

            <div className="run-archive">
              <div className="run-archive-head">
                <div>
                  <strong>BROWSER RUN ARCHIVE ({runHistory.length})</strong>
                  <span>Training progress persists locally — resume any saved Q-table or export Matplotlib charts.</span>
                </div>
                <div className="run-archive-actions">
                  <button type="button" disabled={rewards.length === 0} onClick={() => archiveCurrentRun()}>
                    <Save size={12} /> SAVE RUN
                  </button>
                  <button
                    type="button"
                    disabled={runHistory.length === 0}
                    onClick={() => {
                      setRunHistory(clearRunHistory());
                      notify("Cleared saved run history.");
                    }}
                  >
                    <Trash2 size={12} /> CLEAR
                  </button>
                </div>
              </div>
              {runHistory.length === 0 ? (
                <div className="run-empty">
                  Complete a training run or click “Save Run” to keep Q-table snapshots ready across browser reloads.
                </div>
              ) : (
                <div className="run-list">
                  {runHistory.map((run) => (
                    <div className="run-row" key={run.id}>
                      <div className="run-meta">
                        <b>
                          {run.mapLabel} · {run.algorithm}
                        </b>
                        <small>
                          {run.episodes} ep · Mean/20 {run.meanLast20.toFixed(2)} ·{" "}
                          {run.greedyReached && run.greedySteps !== null ? `${run.greedySteps} steps` : "Not converged"} ·{" "}
                          {run.createdAt}
                        </small>
                      </div>
                      <div className="run-actions">
                        <button type="button" className="resume-btn" onClick={() => handleResumeRun(run)}>
                          <History size={12} /> RESUME
                        </button>
                        <button type="button" onClick={() => handleDownloadSavedRunPng(run)} title="Download Matplotlib Report PNG">
                          <ImageDown size={12} /> PNG
                        </button>
                        <button
                          type="button"
                          onClick={() => setRunHistory(deleteRunHistory(run.id))}
                          title="Delete saved run"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          <aside className="control-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">CONTROL SURFACE</span>
                <h2>Training setup</h2>
              </div>
              <Gauge size={20} />
            </div>

            <label className="field-label">ENVIRONMENT PRESET</label>
            <div className="select-wrap">
              <select
                value={presetIndex}
                onChange={(e) => {
                  const idx = Number(e.target.value);
                  if (idx >= 0) selectPreset(idx);
                }}
              >
                {presetIndex < 0 && <option value={-1}>{mapConfig.label}</option>}
                {PRESET_MAPS.map((p, i) => (
                  <option value={i} key={p.name}>
                    {p.label}
                  </option>
                ))}
              </select>
              <ChevronDown size={15} />
            </div>
            <p className="field-note">
              {mapConfig.description}. Goal reward +{mapConfig.goal_reward}, step {mapConfig.step_reward}.
            </p>

            <div className="panel-section">
              <label className="field-label">LEARNING ALGORITHM</label>
              <div className="segmented">
                {(["Q-Learning", "SARSA", "Double Q"] as Algorithm[]).map((a) => (
                  <button
                    type="button"
                    key={a}
                    className={algorithm === a ? "active" : ""}
                    onClick={() => setAlgorithm(a)}
                  >
                    {a}
                  </button>
                ))}
              </div>
              <div className="algorithm-note">
                <Zap size={14} />
                <span>
                  <b>{algorithm}</b>
                  {algorithm === "SARSA"
                    ? "On-policy · risk-aware updates"
                    : algorithm === "Double Q"
                      ? "Dual estimator · reduced max bias"
                      : "Off-policy · greedy Bellman target"}
                </span>
              </div>
            </div>

            <div className="panel-section parameters">
              <div className="section-label">
                <label className="field-label">HYPERPARAMETERS</label>
                <button
                  type="button"
                  onClick={() => setParams({ ...DEFAULT_HYPERPARAMS, episodes: mapConfig.episodes })}
                >
                  RESET
                </button>
              </div>
              <SliderRow
                label="Learning rate"
                symbol="α"
                value={params.alpha}
                min={0.05}
                max={1.0}
                step={0.05}
                onChange={(v) => setParams((p) => ({ ...p, alpha: v }))}
              />
              <SliderRow
                label="Discount factor"
                symbol="γ"
                value={params.gamma}
                min={0.5}
                max={0.99}
                step={0.01}
                onChange={(v) => setParams((p) => ({ ...p, gamma: v }))}
              />
              <SliderRow
                label="Initial exploration"
                symbol="ε"
                value={params.epsilon}
                min={0.1}
                max={1.0}
                step={0.01}
                onChange={(v) => setParams((p) => ({ ...p, epsilon: v }))}
              />
              <SliderRow
                label="Exploration decay"
                value={params.decay}
                min={0.95}
                max={0.999}
                step={0.001}
                onChange={(v) => setParams((p) => ({ ...p, decay: v }))}
              />
              <SliderRow
                label="Stochastic slip"
                value={params.slipProb}
                min={0}
                max={0.3}
                step={0.01}
                suffix="%"
                onChange={(v) => setParams((p) => ({ ...p, slipProb: v }))}
              />
              <div className="input-pair">
                <label>
                  EPISODES
                  <input
                    type="number"
                    min={50}
                    max={1000}
                    value={params.episodes}
                    onChange={(e) =>
                      setParams((p) => ({ ...p, episodes: Math.max(10, Math.min(2000, Number(e.target.value) || 300)) }))
                    }
                  />
                </label>
                <label>
                  RANDOM SEED
                  <input
                    type="number"
                    value={params.seed}
                    onChange={(e) => setParams((p) => ({ ...p, seed: Number(e.target.value) || 0 }))}
                  />
                </label>
              </div>
            </div>

            <div className="learning-card">
              <div>
                <span className="field-label">LIVE REWARD SIGNAL</span>
                <span className="badge">LAST 20 MA</span>
              </div>
              <LiveSparkline rewards={rewards} />
              <div className="chart-labels">
                <span>EP 0</span>
                <span>EP {Math.round(targetEpisodes / 2)}</span>
                <span>EP {targetEpisodes}</span>
              </div>
              <div className="chart-export-row">
                <button type="button" disabled={rewards.length === 0} onClick={handleDownloadCurrentReportPng}>
                  <ImageDown size={13} /> REPORT PNG
                </button>
                <button
                  type="button"
                  disabled={rewards.length === 0}
                  onClick={() => {
                    downloadPolicyHeatmapPng(mapConfig, algorithm, qTable, greedyPath, rewards.length);
                    notify("Downloaded Matplotlib heatmap PNG.");
                  }}
                >
                  <ImageDown size={13} /> HEATMAP PNG
                </button>
              </div>
            </div>
          </aside>
        </div>
      )}

      {tab === "Compare" && (
        <CompareView
          mapConfig={mapConfig}
          params={params}
          entries={benchmarkEntries}
          reachable={reachable}
          onRunBenchmark={triggerBenchmark}
        />
      )}

      {tab === "Q-Table & Math" && (
        <TableView
          algorithm={algorithm}
          mapConfig={mapConfig}
          qTable={qTable}
          rewards={rewards}
          onDownloadReportPng={handleDownloadCurrentReportPng}
        />
      )}

      {tab === "Guide & Docs" && (
        <GuideView
          onOpenPortalPlayground={() => {
            selectPreset(1);
            setTab("Playground");
          }}
          onOpenCliffBenchmark={() => {
            selectPreset(3);
            setTab("Compare");
          }}
        />
      )}

      {legalTab && (
        <LegalModal
          tab={legalTab}
          onSwitchTab={setLegalTab}
          onClearAllData={() => {
            clearActiveSession();
            setRunHistory(clearRunHistory());
            rebuildSimulation();
            setLegalTab(null);
            notify("Cleared local Q-tables, session progress, and saved runs.");
          }}
          onClose={() => setLegalTab(null)}
        />
      )}

      <footer className="studio-footer">
        <span>GRIDWORLD RL STUDIO · CLIENT-SIDE SIMULATION</span>
        <div>
          <button type="button" onClick={() => setLegalTab("privacy")}>
            Privacy Policy
          </button>
          <button type="button" onClick={() => setLegalTab("terms")}>
            Terms of Service
          </button>
          <button type="button" onClick={() => setLegalTab("privacy")}>
            Clear Local Data
          </button>
        </div>
      </footer>

      {toast && (
        <div className={`rl-toast ${toast.tone === "err" ? "err" : ""}`} role="status">
          {toast.msg}
        </div>
      )}
    </main>
  );
}
