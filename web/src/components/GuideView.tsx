import {
  ArrowRight,
  BookOpen,
  Compass,
  Cpu,
  Flag,
  Play,
  ShieldAlert,
  Sparkles,
  Waypoints,
} from "lucide-react";

export function GuideView({
  onOpenPortalPlayground,
  onOpenCliffBenchmark,
}: {
  onOpenPortalPlayground: () => void;
  onOpenCliffBenchmark: () => void;
}) {
  return (
    <section className="subview guide-view">
      <div className="subview-head">
        <div>
          <span className="eyebrow">DOCUMENTATION / REINFORCEMENT LEARNING FIELD GUIDE</span>
          <h1>Understanding Q-Learning &amp; GridWorld</h1>
          <p className="guide-subtitle">
            New to Reinforcement Learning? Here is a clear visual walkthrough of what the agent sees, how it learns
            from trial and error without a teacher, and what every slider in the Playground controls.
          </p>
        </div>
        <div className="guide-cta-row">
          <button type="button" className="btn-train" onClick={onOpenPortalPlayground}>
            <Play size={14} /> Try Portal Arena
          </button>
          <button type="button" className="btn-secondary-rl" onClick={onOpenCliffBenchmark}>
            <Compass size={14} /> Run Cliff Walk Benchmark
          </button>
        </div>
      </div>

      {/* Section 01: Core Loop & Map Tiles */}
      <div className="guide-grid two-col">
        <article className="panel guide-card">
          <div className="guide-card-head">
            <span className="guide-num">01</span>
            <div>
              <h2>What is Reinforcement Learning here?</h2>
              <p>Learning an optimal navigation policy through trial, reward, and memory.</p>
            </div>
            <BookOpen size={18} className="guide-icon" />
          </div>
          <p className="guide-body">
            Unlike supervised ML (which learns from labeled examples), an <strong>RL Agent</strong> starts knowing
            nothing about the grid. Each episode, it wakes up at <strong>Start (S)</strong>, chooses one of four actions{" "}
            <code>UP, DOWN, RIGHT, LEFT</code>, receives a numeric <strong>reward r</strong>, and lands in a next cell{" "}
            <code>s′</code>. Over hundreds of episodes, it discovers which path maximizes total long-term reward while
            avoiding hazards.
          </p>
          <div className="concept-pills">
            <div>
              <strong>State (s)</strong>
              <span>Current (row, col) cell index</span>
            </div>
            <div>
              <strong>Action (a)</strong>
              <span>Move ↑ ↓ → ←</span>
            </div>
            <div>
              <strong>Reward (r)</strong>
              <span>Scalar feedback signal per step</span>
            </div>
            <div>
              <strong>Policy π(s)</strong>
              <span>Best action to take in cell s</span>
            </div>
          </div>
        </article>

        <article className="panel guide-card">
          <div className="guide-card-head">
            <span className="guide-num">02</span>
            <div>
              <h2>GridWorld Tile &amp; Reward Rules</h2>
              <p>Every square on the map shapes how the agent values its path.</p>
            </div>
            <Waypoints size={18} className="guide-icon" />
          </div>
          <div className="legend-grid">
            <div className="legend-item start">
              <b>S</b>
              <div>
                <strong>Start Cell</strong>
                <span>Episode spawn location</span>
              </div>
            </div>
            <div className="legend-item goal">
              <b>G</b>
              <div>
                <strong>Goal (+10)</strong>
                <span>Terminal target reward ending episode</span>
              </div>
            </div>
            <div className="legend-item portal">
              <b>P</b>
              <div>
                <strong>Portal Shortcut (+3)</strong>
                <span>Teleports agent across walls with bonus</span>
              </div>
            </div>
            <div className="legend-item wall">
              <b>×</b>
              <div>
                <strong>Solid Wall</strong>
                <span>Blocked obstacle — agent bounces back</span>
              </div>
            </div>
            <div className="legend-item hazard">
              <b>H</b>
              <div>
                <strong>Hazard / Cliff (-20)</strong>
                <span>Severe penalty zone (terminal trap)</span>
              </div>
            </div>
            <div className="legend-item step">
              <b>·</b>
              <div>
                <strong>Empty Step (-1)</strong>
                <span>Small step penalty encouraging shorter paths</span>
              </div>
            </div>
          </div>
        </article>
      </div>

      {/* Section 02: How Q-Learning Updates Work + Hyperparameters */}
      <div className="guide-grid">
        <article className="panel guide-card">
          <div className="guide-card-head">
            <span className="guide-num">03</span>
            <div>
              <h2>How the Q-Table &amp; Bellman Update Work</h2>
              <p>Turning raw exploration into a reliable navigation brain.</p>
            </div>
            <Cpu size={18} className="guide-icon" />
          </div>

          <div className="bellman-box">
            <span className="bellman-label">THE Q-LEARNING UPDATE RULE</span>
            <code>Q(s, a) &larr; Q(s, a) + α · [ r + γ · max Q(s′, a′) − Q(s, a) ]</code>
            <p>
              <strong>Worked example:</strong> Suppose <code>Q(s, RIGHT) = 0</code>, learning rate{" "}
              <code>α = 0.5</code>, discount <code>γ = 0.95</code>, and moving right reaches the Goal for{" "}
              <code>r = +10</code>. The new estimate becomes{" "}
              <code>0 + 0.5 × (10 − 0) = +5.0</code>. On future visits, value propagates backward to earlier cells!
            </p>
          </div>

          <div className="knob-grid">
            <div className="knob-card">
              <div className="knob-head">
                <strong>Learning Rate</strong>
                <code>α (alpha)</code>
              </div>
              <p>
                Controls how aggressively new rewards overwrite old Q-values. High α learns fast on deterministic maps;
                lower α smooths out noisy/slippery maps.
              </p>
            </div>
            <div className="knob-card">
              <div className="knob-head">
                <strong>Discount Factor</strong>
                <code>γ (gamma)</code>
              </div>
              <p>
                Weights future rewards vs immediate rewards. Near <code>0.95</code> the agent plans long-horizon paths;
                near <code>0.5</code> it becomes myopic.
              </p>
            </div>
            <div className="knob-card">
              <div className="knob-head">
                <strong>Exploration &amp; Decay</strong>
                <code>ε (epsilon)</code>
              </div>
              <p>
                With probability <code>ε</code>, the agent picks a random move to discover shortcuts; otherwise it takes
                the best known action. Decay shifts it from exploring to exploiting.
              </p>
            </div>
            <div className="knob-card">
              <div className="knob-head">
                <strong>Stochastic Slip</strong>
                <code>slip_prob</code>
              </div>
              <p>
                Simulates real-world uncertainty: with probability <code>slip_prob</code>, an intended move slips 90°
                sideways — testing whether the policy stays safe.
              </p>
            </div>
          </div>
        </article>
      </div>

      {/* Section 03: Algorithm Comparison & Workflow */}
      <div className="guide-grid three-col">
        <article className="panel guide-card algo-doc qlearning">
          <div className="algo-tag">OFF-POLICY</div>
          <h3>Q-Learning</h3>
          <p>
            Always updates using the <strong>greedy best next action</strong> (<code>max Q(s′, a′)</code>), even while
            still exploring randomly. Learns the mathematically shortest path right along the edge of cliffs.
          </p>
        </article>

        <article className="panel guide-card algo-doc sarsa">
          <div className="algo-tag">ON-POLICY</div>
          <h3>SARSA</h3>
          <p>
            Updates using the action it <strong>actually chose</strong> next (including random <code>ε</code> slips).
            Learns a safer detour away from cliffs — test both on <em>Cliff Walk 5×10</em> in Compare!
          </p>
        </article>

        <article className="panel guide-card algo-doc doubleq">
          <div className="algo-tag">DUAL ESTIMATOR</div>
          <h3>Double Q-Learning</h3>
          <p>
            Splits knowledge across two tables (<code>Q_A</code> and <code>Q_B</code>) to decouple action selection from
            evaluation, preventing overly optimistic Q-values in stochastic worlds.
          </p>
        </article>
      </div>

      <article className="panel guide-card workflow-strip">
        <div className="guide-card-head">
          <span className="guide-num">04</span>
          <div>
            <h2>How to Experiment in 4 Quick Steps</h2>
            <p>Everything runs live in your browser using the exact same MDP math as the Python backend.</p>
          </div>
          <Sparkles size={18} className="guide-icon" />
        </div>
        <div className="workflow-steps">
          <div>
            <b>1. Pick or Paint a Map</b>
            <span>Load Open 5×5, Portal Arena, Maze 8×8, Cliff Walk — or paint your own Walls, Hazards &amp; Portals.</span>
          </div>
          <div>
            <b>2. Watch Q-Values Propagate</b>
            <span>Hit Train or +50 Ep and watch Arrows, V(s) heatmaps, and the Live Reward Curve stabilize.</span>
          </div>
          <div>
            <b>3. Inspect &amp; Watch Rollout</b>
            <span>Click Watch Rollout to animate the agent’s greedy walk, or click any cell to inspect its 4 Q-values.</span>
          </div>
          <div>
            <b>4. Compare &amp; Export JSON</b>
            <span>Switch to Compare to benchmark all 3 algorithms head-to-head, or Export JSON for Python training.</span>
          </div>
        </div>
        <div className="workflow-footer">
          <button type="button" className="btn-train" onClick={onOpenPortalPlayground}>
            <Flag size={14} /> Open Playground <ArrowRight size={14} />
          </button>
          <button type="button" className="btn-secondary-rl" onClick={onOpenCliffBenchmark}>
            <ShieldAlert size={14} /> Compare on Cliff Walk <ArrowRight size={14} />
          </button>
        </div>
      </article>
    </section>
  );
}
