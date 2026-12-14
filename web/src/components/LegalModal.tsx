import { useEffect } from "react";
import { ShieldCheck, Trash2, X } from "lucide-react";

export type RlLegalTab = "privacy" | "terms";

export function LegalModal({
  tab,
  onSwitchTab,
  onClearAllData,
  onClose,
}: {
  tab: RlLegalTab;
  onSwitchTab: (next: RlLegalTab) => void;
  onClearAllData: () => void;
  onClose: () => void;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="rl-modal-backdrop" role="presentation" onMouseDown={onClose}>
      <section className="rl-legal-modal" role="dialog" aria-modal="true" onMouseDown={(e) => e.stopPropagation()}>
        <header>
          <div>
            <span className="eyebrow">COMPLIANCE / EFFECTIVE 2026-12-14</span>
            <h2>{tab === "privacy" ? "Privacy Policy & Local Storage" : "Terms of Service"}</h2>
          </div>
          <button type="button" onClick={onClose} aria-label="Close legal modal">
            <X size={17} />
          </button>
        </header>

        <div className="rl-legal-tabs">
          <button type="button" className={tab === "privacy" ? "active" : ""} onClick={() => onSwitchTab("privacy")}>
            Privacy Policy
          </button>
          <button type="button" className={tab === "terms" ? "active" : ""} onClick={() => onSwitchTab("terms")}>
            Terms of Service
          </button>
        </div>

        {tab === "privacy" ? (
          <div className="rl-legal-copy">
            <p className="rl-legal-callout">
              <ShieldCheck size={15} /> Zero personal data is collected, transmitted, or stored on any server.
            </p>
            <h4>1. Client-Only Execution &amp; Browser Storage</h4>
            <p>
              All GridWorld simulations run locally inside your browser. Active Q-tables, map edits, and saved run
              snapshots are stored solely in your device&apos;s <code>localStorage</code> under{" "}
              <code>rl_gridworld_active_session_v1</code> and <code>rl_gridworld_run_history_v1</code>.
            </p>
            <h4>2. Third-Party Resources</h4>
            <p>
              Web typography loads from Google Fonts (<code>fonts.googleapis.com</code> /{" "}
              <code>fonts.gstatic.com</code>). No analytics, advertising pixels, or third-party tracking cookies are
              used.
            </p>
            <h4>3. Children &amp; Data Deletion</h4>
            <p>
              Not knowingly directed at children under 13. You can permanently remove all saved Q-table snapshots from
              this browser at any time below. Contact: <code>muhammad.kamal.hq@gmail.com</code>.
            </p>
            <div className="rl-legal-actions">
              <button type="button" className="rl-danger-btn" onClick={onClearAllData}>
                <Trash2 size={14} /> Clear All Saved Runs &amp; Session
              </button>
            </div>
          </div>
        ) : (
          <div className="rl-legal-copy">
            <h4>1. Educational Use</h4>
            <p>
              RL GridWorld Studio is an interactive educational lab for tabular Q-Learning, SARSA, and Double Q-Learning
              demonstrations. Imported or exported JSON maps remain strictly local to your device.
            </p>
            <h4>2. Disclaimers &amp; Limitation of Liability</h4>
            <p>
              This software is provided &ldquo;AS IS&rdquo; without warranties of any kind. Do not rely on saved browser
              runs as permanent backups. To the fullest extent permitted by law, the author is not liable for any
              incidental loss of exported artifacts or saved simulations.
            </p>
            <h4>3. Attribution &amp; Contact</h4>
            <p>
              Built with React, TypeScript, Vite, and Lucide icons. Inquiries: <code>muhammad.kamal.hq@gmail.com</code>.
            </p>
          </div>
        )}
      </section>
    </div>
  );
}
