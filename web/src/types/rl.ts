export type Algorithm = "Q-Learning" | "SARSA" | "Double Q";
export type Tool = "Inspect" | "Wall" | "Hazard" | "Portal" | "Start" | "Goal" | "Erase";
export type CellKind = "empty" | "wall" | "hazard" | "portal" | "start" | "goal";
export type ArrowStyle = "arrows" | "quiver";
export type HeatmapMode = "viridis" | "plasma" | "off";

export type Coord = [number, number];

export interface Portal {
  from: Coord;
  to: Coord;
  reward: number;
}

export interface MapConfig {
  name: string;
  label: string;
  description: string;
  rows: number;
  cols: number;
  start: Coord;
  goal: Coord;
  obstacles: Coord[];
  hazards: Coord[];
  hazard_reward: number;
  hazard_terminal: boolean;
  portals: Portal[];
  step_reward: number;
  goal_reward: number;
  slip_prob: number;
  episodes: number;
}

export interface HyperParams {
  alpha: number;
  gamma: number;
  epsilon: number;
  minEpsilon: number;
  decay: number;
  slipProb: number;
  episodes: number;
  seed: number;
}

export interface BenchmarkEntry {
  algorithm: Algorithm;
  typeLabel: string;
  color: string;
  qTable: number[][];
  values: number[];
  policy: number[];
  rewards: number[];
  movingAvg: number[];
  meanLast20: number;
  bestReward: number;
  greedyPath: Coord[];
  greedySteps: number;
  reachedGoal: boolean;
  hazardHits: number;
}
