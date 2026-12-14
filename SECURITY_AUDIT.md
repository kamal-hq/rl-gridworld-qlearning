# Security & Compliance Audit — `rl-gridworld-qlearning`

**Audit Date:** 2026-12-14  
**Branch:** `security-compliance-audit`  
**Owner Context Check:** No authentication, no Supabase or SQL database, no backend HTTP server deployed (`web/` runs 100% client-side on Vercel; Python CLI runs offline).

---

## 1. Executive Summary
**Overall Risk Rating:** **LOW**

`rl-gridworld-qlearning` is a client-side Reinforcement Learning interactive studio (Q-Learning, SARSA, Double Q-Learning) paired with an offline Python verification suite. It has no user accounts, no database, no server API routes, and zero secrets in the working tree or git history.

**Top 5 Priorities:**
1. **Deploy with `web/vercel.json`:** Fixed the Vercel `cd web && npm install` Root Directory mismatch so deployments succeed whether Root Directory is set to `web` or `.`.
2. **Apply Strict Security Headers:** Configured `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Strict-Transport-Security`, and `Content-Security-Policy` in `web/vercel.json` and `vercel.json`.
3. **Map JSON Size Guard Applied:** Capped uploaded map files at `512 KB` in `web/src/App.tsx:handleImportMap`.
4. **Update `[CONTACT_EMAIL]` Placeholder:** Replace `[CONTACT_EMAIL]` in `web/src/components/LegalModal.tsx` with your preferred contact email before sharing publicly.
5. **Merge & Deploy on Vercel:** Merge `security-compliance-audit` -> `main`, push to GitHub, and redeploy.

---

## 2. Feature Map & Phase Execution

| Feature | Present | Evidence | Phase Status |
| :--- | :---: | :--- | :--- |
| Framework & Hosting | Yes | React 19 + TypeScript + Vite (`web/`), Python 3 (`src/`, `run_experiments.py`), Vercel | **Phase 0/1 Ran** |
| User Login / Auth / OAuth | No | No auth or session handling | **Phase 2 Skipped** (auth not present) |
| Database (Supabase / SQL) | No | Browser `localStorage` only (`web/src/rl/storage.ts`) | **Phase 3 Skipped** (database not present) |
| Client File Upload (Map JSON) | Yes | Local browser `File.text()` JSON import (`web/src/App.tsx:692`, `parseMapJson` in `engine.ts:463`) | **Phase 4 Ran** |
| Server-Side API Routes | No | Static frontend bundle on Vercel | **Skipped** |
| External APIs / Analytics | Fonts only | Google Fonts (`web/src/index.css:1`) | **Phase 4 Ran** |
| Legal / Compliance UI | Yes | `web/src/components/LegalModal.tsx`, `.studio-footer` in `web/src/App.tsx` | **Phase 5 Ran** |

**Personal Data Map:** Zero personal data is collected. Browser `localStorage` (`rl_gridworld_active_session_v1`, `rl_gridworld_run_history_v1`) stores anonymous Q-tables, map grids, and reward arrays strictly on the user's device.

---

## 3. Findings Table

| ID | Severity | Location | Issue | Status | How to Verify |
| :--- | :--- | :--- | :--- | :--- | :--- |
| RL-01 | High (Build) | `vercel.json`, `web/vercel.json` | Root `vercel.json` ran `cd web` while Vercel Root Directory was `web`, failing deployment. | **Fixed** | Added `web/vercel.json` (`npm install`, `npm run build`, `dist`); run `cd web && npm run build`. |
| RL-02 | Medium | `web/vercel.json`, `vercel.json` | Missing HTTP security headers (`CSP`, `X-Frame-Options`, `nosniff`, `Referrer-Policy`, `HSTS`). | **Fixed** | Inspect headers in `web/vercel.json` and Vercel response headers. |
| RL-03 | Low | `web/src/App.tsx:692-699` | `handleImportMap` read arbitrary-sized JSON files without an upper file size bound. | **Fixed** | Added `512 KB` size limit prior to `file.text()`. |
| RL-04 | Low | `.gitignore`, `.env.example` | `.gitignore` lacked `.env` / `.env.*` ignore rules and `.env.example`. | **Fixed** | Verified `.gitignore` ignores `.env*` and added `.env.example`. |
| RL-05 | Low | `web/src/components/LegalModal.tsx` | Missing Privacy Policy, Terms of Service, and clear-local-storage control. | **Fixed** | Click `Privacy Policy` / `Clear Local Data` in the bottom footer. |

**Dependency Audit (`npm audit`):** `0` vulnerabilities across production and dev dependencies (`rl-gridworld-qlearning/web`).  
**Secrets Scan:** `0` secrets found in working tree or git history.

---

## 4. Commits Made (`security-compliance-audit`)
1. `fix: add web/vercel.json, security headers, and env hygiene`
2. `fix(security): guard map JSON import size`
3. `feat(compliance): add Privacy Policy, Terms of Service, and Clear Local Data modal`
4. `docs(security): add SECURITY_AUDIT.md compliance report`

---

## 5. Manual Actions Required
1. Replace `[CONTACT_EMAIL]` in `web/src/components/LegalModal.tsx` (lines 60 & 79).
2. Merge `security-compliance-audit` -> `main`, push to GitHub, and click **Redeploy** on Vercel.

---

## 6. Shared-Database Notes
Not applicable — no shared database exists.

---

## 7. Items Deliberately Not Changed
- **No backend/auth added:** Simulation, CSV export, and Matplotlib PNG chart export intentionally run 100% locally in the browser with zero server dependencies.

---

## 8. Remaining Risks & 30-Day Follow-Up
- **Low residual risk:** Static SPA with localStorage persistence only.
- **30-Day Check:** Run `npm audit` monthly in `web/` and `pip check` on Python environments if dependencies are updated.
