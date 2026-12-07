import type { Algorithm, BenchmarkEntry, Coord, HyperParams, MapConfig, QSnapshot } from "../types/rl";

// Action indices match Python GridWorld: 0=UP, 1=DOWN, 2=RIGHT, 3=LEFT
const ACTION_DELTAS: Record<number, Coord> = {
  0: [-1, 0],
  1: [1, 0],
  2: [0, 1],
  3: [0, -1],
};

const PERPENDICULAR: Record<number, [number, number]> = {
  0: [2, 3],
  1: [2, 3],
  2: [0, 1],
  3: [0, 1],
};

export function coordKey(r: number, c: number): string {
  return `${r},${c}`;
}

export class SeededRng {
  private state: number;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 1;
  }

  next(): number {
    this.state = (this.state + 0x6d2b79f5) | 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  randInt(maxExclusive: number): number {
    return Math.floor(this.next() * maxExclusive);
  }
}

export class GridWorldEnv {
  readonly rows: number;
  readonly cols: number;
  readonly start: Coord;
  readonly goal: Coord;
  readonly obstacles: Set<string>;
  readonly hazards: Set<string>;
  readonly portals: Map<string, { to: Coord; reward: number }>;
  readonly stepReward: number;
  readonly goalReward: number;
  readonly hazardReward: number;
  readonly hazardTerminal: boolean;
  slipProb: number;
  agentPos: Coord;
  private rng: SeededRng;

  constructor(map: MapConfig, slipProbOverride?: number, seed = 42) {
    this.rows = map.rows;
    this.cols = map.cols;
    this.start = [map.start[0], map.start[1]];
    this.goal = [map.goal[0], map.goal[1]];
    this.obstacles = new Set(map.obstacles.map(([r, c]) => coordKey(r, c)));
    this.hazards = new Set(map.hazards.map(([r, c]) => coordKey(r, c)));
    this.portals = new Map();
    for (const p of map.portals) {
      this.portals.set(coordKey(p.from[0], p.from[1]), {
        to: [p.to[0], p.to[1]],
        reward: p.reward,
      });
    }
    this.stepReward = map.step_reward;
    this.goalReward = map.goal_reward;
    this.hazardReward = map.hazard_reward;
    this.hazardTerminal = map.hazard_terminal;
    this.slipProb = slipProbOverride ?? map.slip_prob;
    this.rng = new SeededRng(seed);
    this.agentPos = [this.start[0], this.start[1]];
  }

  get nStates(): number {
    return this.rows * this.cols;
  }

  get nActions(): number {
    return 4;
  }

  inBounds(r: number, c: number): boolean {
    return r >= 0 && r < this.rows && c >= 0 && c < this.cols;
  }

  toState(r: number, c: number): number {
    return r * this.cols + c;
  }

  toCoord(state: number): Coord {
    return [Math.floor(state / this.cols), state % this.cols];
  }

  isGoalReachable(): boolean {
    if (this.obstacles.has(coordKey(this.start[0], this.start[1]))) return false;
    if (this.obstacles.has(coordKey(this.goal[0], this.goal[1]))) return false;
    const visited = new Set<string>([coordKey(this.start[0], this.start[1])]);
    const queue: Coord[] = [[this.start[0], this.start[1]]];

    while (queue.length > 0) {
      const [r, c] = queue.shift()!;
      if (r === this.goal[0] && c === this.goal[1]) return true;

      for (let a = 0; a < 4; a++) {
        const [dr, dc] = ACTION_DELTAS[a];
        let nr = r + dr;
        let nc = c + dc;
        const key = coordKey(nr, nc);
        if (!this.inBounds(nr, nc) || this.obstacles.has(key)) continue;
        if (this.hazardTerminal && this.hazards.has(key)) continue;

        const portal = this.portals.get(key);
        if (portal) {
          nr = portal.to[0];
          nc = portal.to[1];
          if (this.hazardTerminal && this.hazards.has(coordKey(nr, nc))) continue;
        }
        const finalKey = coordKey(nr, nc);
        if (!visited.has(finalKey)) {
          visited.add(finalKey);
          queue.push([nr, nc]);
        }
      }
    }
    return false;
  }

  reset(): number {
    this.agentPos = [this.start[0], this.start[1]];
    return this.toState(this.agentPos[0], this.agentPos[1]);
  }

  step(action: number): { nextState: number; reward: number; done: boolean; hitHazard: boolean } {
    if (this.agentPos[0] === this.goal[0] && this.agentPos[1] === this.goal[1]) {
      return {
        nextState: this.toState(this.agentPos[0], this.agentPos[1]),
        reward: 0,
        done: true,
        hitHazard: false,
      };
    }

    let eff = action;
    if (this.slipProb > 0 && this.rng.next() < this.slipProb) {
      const perp = PERPENDICULAR[action];
      eff = perp[this.rng.randInt(2)];
    }

    const [dr, dc] = ACTION_DELTAS[eff];
    const nr = this.agentPos[0] + dr;
    const nc = this.agentPos[1] + dc;
    const nextKey = coordKey(nr, nc);

    if (!this.inBounds(nr, nc) || this.obstacles.has(nextKey)) {
      return {
        nextState: this.toState(this.agentPos[0], this.agentPos[1]),
        reward: this.stepReward,
        done: false,
        hitHazard: false,
      };
    }

    const portal = this.portals.get(nextKey);
    if (portal) {
      this.agentPos = [portal.to[0], portal.to[1]];
      const atGoal = this.agentPos[0] === this.goal[0] && this.agentPos[1] === this.goal[1];
      return {
        nextState: this.toState(this.agentPos[0], this.agentPos[1]),
        reward: portal.reward,
        done: atGoal,
        hitHazard: false,
      };
    }

    this.agentPos = [nr, nc];
    if (this.hazards.has(nextKey)) {
      return {
        nextState: this.toState(nr, nc),
        reward: this.hazardReward,
        done: this.hazardTerminal,
        hitHazard: true,
      };
    }
    if (nr === this.goal[0] && nc === this.goal[1]) {
      return {
        nextState: this.toState(nr, nc),
        reward: this.goalReward,
        done: true,
        hitHazard: false,
      };
    }
    return {
      nextState: this.toState(nr, nc),
      reward: this.stepReward,
      done: false,
      hitHazard: false,
    };
  }
}

export interface AgentInstance {
  readonly algorithm: Algorithm;
  epsilon: number;
  act(state: number, greedy?: boolean): number;
  updateQLearning(s: number, a: number, r: number, s2: number, done: boolean): void;
  updateSarsa(s: number, a: number, r: number, s2: number, a2: number, done: boolean): void;
  decayEpsilon(): void;
  getQ(): number[][];
  getSnapshot(): QSnapshot;
  loadSnapshot(snap: QSnapshot): void;
  getValues(): number[];
  getPolicy(): number[];
  reset(initialEpsilon: number): void;
}

function zerosTable(nStates: number, nActions: number): number[][] {
  return Array.from({ length: nStates }, () => Array(nActions).fill(0));
}

function argmaxWithTieBreak(row: number[], rng: SeededRng): number {
  let maxVal = -Infinity;
  for (const v of row) {
    if (v > maxVal) maxVal = v;
  }
  const best: number[] = [];
  for (let i = 0; i < row.length; i++) {
    if (Math.abs(row[i] - maxVal) < 1e-12) best.push(i);
  }
  return best[rng.randInt(best.length)];
}

function argmaxStrict(row: number[]): number {
  let bestIdx = 0;
  let bestVal = row[0];
  for (let i = 1; i < row.length; i++) {
    if (row[i] > bestVal) {
      bestVal = row[i];
      bestIdx = i;
    }
  }
  return bestIdx;
}

export function createAgent(
  algorithm: Algorithm,
  nStates: number,
  params: HyperParams,
  rng: SeededRng,
): AgentInstance {
  let q1 = zerosTable(nStates, 4);
  let q2 = zerosTable(nStates, 4);
  let epsilon = params.epsilon;

  const combinedRow = (s: number): number[] => {
    if (algorithm !== "Double Q") return q1[s];
    return [0, 1, 2, 3].map((a) => (q1[s][a] + q2[s][a]) / 2);
  };

  return {
    algorithm,
    get epsilon() {
      return epsilon;
    },
    set epsilon(val: number) {
      epsilon = val;
    },
    act(state: number, greedy = false): number {
      if (!greedy && rng.next() < epsilon) {
        return rng.randInt(4);
      }
      return argmaxWithTieBreak(combinedRow(state), rng);
    },
    updateQLearning(s: number, a: number, r: number, s2: number, done: boolean): void {
      if (algorithm === "Double Q") {
        if (rng.next() < 0.5) {
          const bestA = argmaxStrict(q1[s2]);
          const target = done ? r : r + params.gamma * q2[s2][bestA];
          q1[s][a] += params.alpha * (target - q1[s][a]);
        } else {
          const bestA = argmaxStrict(q2[s2]);
          const target = done ? r : r + params.gamma * q1[s2][bestA];
          q2[s][a] += params.alpha * (target - q2[s][a]);
        }
        return;
      }
      const nextMax = Math.max(...q1[s2]);
      const target = done ? r : r + params.gamma * nextMax;
      q1[s][a] += params.alpha * (target - q1[s][a]);
    },
    updateSarsa(s: number, a: number, r: number, s2: number, a2: number, done: boolean): void {
      const target = done ? r : r + params.gamma * q1[s2][a2];
      q1[s][a] += params.alpha * (target - q1[s][a]);
    },
    decayEpsilon(): void {
      epsilon = Math.max(params.minEpsilon, epsilon * params.decay);
    },
    getQ(): number[][] {
      if (algorithm !== "Double Q") {
        return q1.map((row) => [...row]);
      }
      return q1.map((row, s) => row.map((v, a) => (v + q2[s][a]) / 2));
    },
    getSnapshot(): QSnapshot {
      return {
        q1: q1.map((row) => [...row]),
        q2: q2.map((row) => [...row]),
        epsilon,
      };
    },
    loadSnapshot(snap: QSnapshot): void {
      if (Array.isArray(snap.q1) && snap.q1.length === nStates) {
        q1 = snap.q1.map((row) => (Array.isArray(row) && row.length === 4 ? [...row] : [0, 0, 0, 0]));
      }
      if (Array.isArray(snap.q2) && snap.q2.length === nStates) {
        q2 = snap.q2.map((row) => (Array.isArray(row) && row.length === 4 ? [...row] : [0, 0, 0, 0]));
      }
      if (typeof snap.epsilon === "number" && Number.isFinite(snap.epsilon)) {
        epsilon = snap.epsilon;
      }
    },
    getValues(): number[] {
      return Array.from({ length: nStates }, (_, s) => Math.max(...combinedRow(s)));
    },
    getPolicy(): number[] {
      return Array.from({ length: nStates }, (_, s) => argmaxStrict(combinedRow(s)));
    },
    reset(initialEpsilon: number): void {
      q1 = zerosTable(nStates, 4);
      q2 = zerosTable(nStates, 4);
      epsilon = initialEpsilon;
    },
  };
}

export function runOneEpisode(
  env: GridWorldEnv,
  agent: AgentInstance,
  maxSteps = 400,
): { reward: number; steps: number; hazardHits: number } {
  let state = env.reset();
  let totalReward = 0;
  let steps = 0;
  let hazardHits = 0;
  const isSarsa = agent.algorithm === "SARSA";
  let action = isSarsa ? agent.act(state) : 0;

  for (let t = 0; t < maxSteps; t++) {
    if (!isSarsa) {
      action = agent.act(state);
    }
    const { nextState, reward, done, hitHazard } = env.step(action);
    if (hitHazard) hazardHits++;

    if (isSarsa) {
      const nextAction = agent.act(nextState);
      agent.updateSarsa(state, action, reward, nextState, nextAction, done);
      action = nextAction;
    } else {
      agent.updateQLearning(state, action, reward, nextState, done);
    }

    state = nextState;
    totalReward += reward;
    steps++;
    if (done) break;
  }

  agent.decayEpsilon();
  return { reward: totalReward, steps, hazardHits };
}

export function greedyRollout(
  env: GridWorldEnv,
  agent: AgentInstance,
  maxSteps = 120,
): { path: Coord[]; reachedGoal: boolean; steps: number } {
  const savedSlip = env.slipProb;
  env.slipProb = 0;
  try {
    let state = env.reset();
    const path: Coord[] = [[env.agentPos[0], env.agentPos[1]]];
    const visited = new Set<number>([state]);
    let steps = 0;
    let done = false;

    while (!done && steps < maxSteps) {
      const action = agent.act(state, true);
      const res = env.step(action);
      path.push([env.agentPos[0], env.agentPos[1]]);
      steps++;
      done = res.done;
      if (visited.has(res.nextState) && !done) break;
      visited.add(res.nextState);
      state = res.nextState;
    }

    const reachedGoal = env.agentPos[0] === env.goal[0] && env.agentPos[1] === env.goal[1];
    return { path, reachedGoal, steps };
  } finally {
    env.slipProb = savedSlip;
  }
}

export function computeMovingAvg(values: number[], window = 20): number[] {
  return values.map((_, idx) => {
    const start = Math.max(0, idx - window + 1);
    const slice = values.slice(start, idx + 1);
    return slice.reduce((sum, v) => sum + v, 0) / slice.length;
  });
}

export function runBenchmark(map: MapConfig, params: HyperParams): BenchmarkEntry[] {
  const specs: { algorithm: Algorithm; typeLabel: string; color: string }[] = [
    { algorithm: "Q-Learning", typeLabel: "OFF-POLICY", color: "#d9ff43" },
    { algorithm: "SARSA", typeLabel: "ON-POLICY", color: "#ff4d3d" },
    { algorithm: "Double Q", typeLabel: "DUAL ESTIMATOR", color: "#72e6ff" },
  ];

  return specs.map(({ algorithm, typeLabel, color }) => {
    const env = new GridWorldEnv(map, params.slipProb, params.seed);
    const rng = new SeededRng(params.seed);
    const agent = createAgent(algorithm, env.nStates, params, rng);
    const rewards: number[] = [];
    let hazardHits = 0;

    for (let ep = 0; ep < params.episodes; ep++) {
      const res = runOneEpisode(env, agent);
      rewards.push(res.reward);
      hazardHits += res.hazardHits;
    }

    const movingAvg = computeMovingAvg(rewards, 20);
    const tail = rewards.slice(-20);
    const meanLast20 = tail.length > 0 ? tail.reduce((a, b) => a + b, 0) / tail.length : 0;
    const bestReward = rewards.length > 0 ? Math.max(...rewards) : 0;
    const rollout = greedyRollout(env, agent);

    return {
      algorithm,
      typeLabel,
      color,
      qTable: agent.getQ(),
      values: agent.getValues(),
      policy: agent.getPolicy(),
      rewards,
      movingAvg,
      meanLast20,
      bestReward,
      greedyPath: rollout.path,
      greedySteps: rollout.steps,
      reachedGoal: rollout.reachedGoal,
      hazardHits,
    };
  });
}

export function exportMapJson(map: MapConfig): string {
  const payload = {
    name: map.name,
    rows: map.rows,
    cols: map.cols,
    start: map.start,
    goal: map.goal,
    obstacles: map.obstacles,
    hazards: map.hazards,
    hazard_reward: map.hazard_reward,
    hazard_terminal: map.hazard_terminal,
    portals: map.portals,
    step_reward: map.step_reward,
    goal_reward: map.goal_reward,
    slip_prob: map.slip_prob,
    episodes: map.episodes,
  };
  return JSON.stringify(payload, null, 2);
}

export function parseMapJson(raw: string): MapConfig {
  const data = JSON.parse(raw) as Record<string, unknown>;
  const rows = Number(data.rows);
  const cols = Number(data.cols);
  if (!Number.isInteger(rows) || rows < 2 || rows > 16 || !Number.isInteger(cols) || cols < 2 || cols > 16) {
    throw new Error("Map rows and cols must be integers between 2 and 16.");
  }
  const start = data.start as Coord;
  const goal = data.goal as Coord;
  if (!Array.isArray(start) || start.length !== 2 || !Array.isArray(goal) || goal.length !== 2) {
    throw new Error("Map must define [row, col] start and goal coordinates.");
  }
  const cfg: MapConfig = {
    name: typeof data.name === "string" && data.name.trim() ? data.name.trim() : "custom_map",
    label: typeof data.name === "string" && data.name.trim() ? data.name.trim() : "Imported Map",
    description: "Custom JSON environment",
    rows,
    cols,
    start: [Number(start[0]), Number(start[1])],
    goal: [Number(goal[0]), Number(goal[1])],
    obstacles: Array.isArray(data.obstacles)
      ? (data.obstacles as Coord[]).map(([r, c]) => [Number(r), Number(c)])
      : [],
    hazards: Array.isArray(data.hazards)
      ? (data.hazards as Coord[]).map(([r, c]) => [Number(r), Number(c)])
      : [],
    hazard_reward: typeof data.hazard_reward === "number" ? data.hazard_reward : -20.0,
    hazard_terminal: typeof data.hazard_terminal === "boolean" ? data.hazard_terminal : true,
    portals: Array.isArray(data.portals)
      ? (data.portals as { from: Coord; to: Coord; reward: number }[]).map((p) => ({
          from: [Number(p.from[0]), Number(p.from[1])],
          to: [Number(p.to[0]), Number(p.to[1])],
          reward: Number(p.reward ?? 3),
        }))
      : [],
    step_reward: typeof data.step_reward === "number" ? data.step_reward : -1.0,
    goal_reward: typeof data.goal_reward === "number" ? data.goal_reward : 10.0,
    slip_prob: typeof data.slip_prob === "number" ? data.slip_prob : 0.0,
    episodes: typeof data.episodes === "number" ? data.episodes : 300,
  };
  const env = new GridWorldEnv(cfg);
  if (!env.isGoalReachable()) {
    throw new Error("Imported map has an unreachable goal from start.");
  }
  return cfg;
}
