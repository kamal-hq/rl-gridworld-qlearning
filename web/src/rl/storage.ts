import type { ActiveSessionSnapshot, SavedRun } from "../types/rl";

const ACTIVE_SESSION_KEY = "rl_gridworld_active_session_v1";
const RUN_HISTORY_KEY = "rl_gridworld_run_history_v1";
const MAX_SAVED_RUNS = 12;

export function loadActiveSession(): ActiveSessionSnapshot | null {
  try {
    const raw = window.localStorage.getItem(ACTIVE_SESSION_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as ActiveSessionSnapshot;
    if (
      !parsed ||
      typeof parsed !== "object" ||
      !parsed.mapConfig ||
      !parsed.params ||
      !parsed.qSnapshot ||
      !Array.isArray(parsed.rewards)
    ) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function saveActiveSession(session: ActiveSessionSnapshot): void {
  try {
    window.localStorage.setItem(ACTIVE_SESSION_KEY, JSON.stringify(session));
  } catch {
    // Ignore quota / privacy mode storage errors
  }
}

export function clearActiveSession(): void {
  try {
    window.localStorage.removeItem(ACTIVE_SESSION_KEY);
  } catch {
    // Ignore
  }
}

export function loadRunHistory(): SavedRun[] {
  try {
    const raw = window.localStorage.getItem(RUN_HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as SavedRun[]) : [];
  } catch {
    return [];
  }
}

export function appendRunHistory(run: SavedRun): SavedRun[] {
  const existing = loadRunHistory();
  const next = [run, ...existing].slice(0, MAX_SAVED_RUNS);
  try {
    window.localStorage.setItem(RUN_HISTORY_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage limits
  }
  return next;
}

export function deleteRunHistory(id: string): SavedRun[] {
  const next = loadRunHistory().filter((r) => r.id !== id);
  try {
    window.localStorage.setItem(RUN_HISTORY_KEY, JSON.stringify(next));
  } catch {
    // Ignore
  }
  return next;
}

export function clearRunHistory(): SavedRun[] {
  try {
    window.localStorage.removeItem(RUN_HISTORY_KEY);
  } catch {
    // Ignore
  }
  return [];
}
