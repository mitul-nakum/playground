---
name: algo-tick-simulation-low-free
description: >-
  Designs, builds, audits, and optimizes a strictly causal raw bid/ask tick-data trading
  algorithm simulator following the three-stage principle (improve entry quality first,
  improve exit second, optimize lot sizing last), wires it into the Django Web Backtest UI,
  and verifies out-of-sample walk-forward stability via /swarm before live implementation.
---

# Trading Algorithm Tick Simulation & Optimization (`/swarm`)

Use this skill whenever creating a new trading strategy simulator, upgrading an existing simulator, or researching strategy improvements before live MT5 implementation.

## Non-Negotiable Core Principles

1. **Raw Bid/Ask Tick Data + Strictly Causal Tick TA Only**
   - Every simulated execution and every technical indicator or synthetic bar (M1/M5/H4 candles, Renko bricks, swing highs/lows, EMA, RSI, ATR, realized semivariance) **must be derived incrementally from incoming raw ticks** (`bid`, `ask`, `time_msc`).
   - **Zero lookahead**: never precompute indicators on full OHLC arrays, never read future bar timestamps, and never assume mid-price fills. Long entries and short exits fill at `ask`; short entries and long exits fill at `bid`, accounting for live tick spread, slippage, and intra-tick adverse excursion (SL checked conservatively before TP when ambiguous).
   - **Reusable O(1) Core**: structure pure indicator and signal state machines cleanly (`trading/<name>_simulator.py`) with `O(1)` incremental per-tick updates so `algo-live-implementation` can reuse the exact math in live MT5.

2. **Strict Three-Stage Optimization Order**
   > **One Principle: Improve the entry quality first, improve the exit second, and optimize lot sizing last.**
   - **Stage 1 — Entry Quality First**: Hold lot size fixed at a constant unit lot (`0.01` or `1.0`) and use a simple baseline structural/fixed-R exit. Optimize entry triggers, microstructure confirmation, chop/regime filters, and session gates first. Do not proceed unless fixed-lot entries show positive raw expectancy.
   - **Stage 2 — Exit Quality Second**: Freeze Stage 1 entry parameters and keep fixed unit lot sizing. Optimize SL placement, TP1/partial profit splits, break-even shifts, trailing stops, and time/structure invalidation exits to maximize Profit Factor, Sortino, and MFE capture while cutting MAE tail risk.
   - **Stage 3 — Lot Sizing Last**: Freeze both entry and exit parameters completely. Only now evaluate position sizing (`fixed`, `risk_pct`, drawdown throttles, margin/leverage caps). Never use lot scaling or martingale sizing to disguise negative fixed-lot expectancy.

## Companion Skills to Activate by Task

Workers must read and apply the matching workspace skills from `.agent/skills/`:

- **Strategy Math, Microstructure & Causality**: `quant-analyst`, `backtesting-frameworks`
- **Risk Controls & Performance Metrics**: `risk-manager`, `risk-metrics-calculation`
- **Fast Tick Loops & Clean State Machines**: `python-performance-optimization`, `python-pro`
- **TDD Edge-Case & Anti-Lookahead Testing**: `python-testing-patterns`, `unit-testing-test-generate`, `debugger`, `debugging-strategies`
- **Django Web Backtest UI Integration**: `django-pro`, `ui-ux-designer`, `kpi-dashboard-design`, `javascript-pro`, `frontend-security-coder`, `backend-security-coder`

---

## `/swarm` Execution Workflow

When invoked, run `/swarm` in isolated git worktrees with these exact worker roles and model assignments:

### 1. Causal Tick Simulator & TDD Edge-Case Suite
- **Worker**: `sim-architect` | **Model**: `Gemini 4 Hydrogen Medium`
- **Skills to load**: `quant-analyst`, `backtesting-frameworks`, `python-performance-optimization`, `python-pro`, `python-testing-patterns`, `unit-testing-test-generate`
- **Responsibilities**:
  1. Write failing `stdlib unittest` tests first in `tests/test_<name>_simulator.py` covering:
     - **Prefix-causality invariance**: feeding ticks `0..t` produces the exact same indicator/signal state at tick `t` as feeding `0..T` (`T > t`).
     - **Microstructure stress cases**: spread widening spikes, gap-through-SL slippage fills, duplicate/zero-delta millisecond ticks, session rollover resets, and cent/standard contract sizing.
  2. Implement the causal tick simulator (`trading/<name>_simulator.py` and optional CLI runner in `scripts/`) using incremental `O(1)` updates over raw `bid`/`ask` tick streams.

### 2. Three-Stage Walk-Forward Parameter Sweeps
- **Workers (2 Parallel)**: `wf-sweep-grid` & `wf-sweep-models` | **Model**: `Gemini 4 Hydrogen Low`
- **Skills to load**: `backtesting-frameworks`, `risk-manager`, `risk-metrics-calculation`, `python-performance-optimization`
- **Responsibilities**:
  Build and run Python/CLI tick backtest sweeps across chronological train/validation walk-forward splits strictly in three sequential stages (locate broad stable parameter plateaus, never single-point spikes):
  - **Mandatory 2024 + Full-History Coverage**: Always include the full available multi-year dataset—specifically **`2024` (`2024-01-01`–`2024-12-31`)**, **`2025`**, and **`2026`** (e.g., train/select on `2024–2025` or `2024`, validate OOS on `2026`, and verify all-years-positive consistency). Never skip `2024` when `2024` tick/1m data exists.
  - **All-Years-Positive Consistency Gate**: Every finalised combo/sleeve must be profitable in **every calendar year** (`2024 > 0%`, `2025 > 0%`, `2026 > 0%`) before promotion to portfolio combination or live deployment.
  1. **Stage A — Entry Sweep (Fixed Unit Lot + Baseline Exit)**:
     - `wf-sweep-grid`: sweep continuous entry thresholds, volatility/ATR bands, and session windows.
     - `wf-sweep-models`: compare discrete entry confirmations, structural break/sweep rules, and chop/regime filters.
     - *Gate*: Freeze winning entry logic before starting Stage B.
  2. **Stage B — Exit Sweep (Frozen Entries + Fixed Unit Lot)**:
     - `wf-sweep-grid`: sweep SL buffers, R-multiples, TP1 split ratios, and break-even triggers.
     - `wf-sweep-models`: compare trailing stop modes, partial runner management, and chop/time exits.
     - *Gate*: Freeze winning exit logic before starting Stage C.
  3. **Stage C — Lot Sizing & Risk Sweep (Frozen Entries & Exits)**:
     - Evaluate `risk_pct`, max daily/account drawdown circuit breakers, and margin/lot caps; report Sharpe, Sortino, Calmar, Profit Factor, Expectancy, Win Rate, and Max Drawdown across train and out-of-sample validation periods.

### 3. Django Web Backtest UI Integration
- **Worker**: `backtest-ui-integrator` | **Model**: `Gemini 4 Hydrogen Low`
- **Skills to load**: `django-pro`, `ui-ux-designer`, `kpi-dashboard-design`, `javascript-pro`, `frontend-security-coder`, `backend-security-coder`
- **Responsibilities**:
  1. Wire the simulator and its winning default parameters into the Web Backtest engine and views (`trading/backtest_engine.py`, `trading/views.py`, `templates/trading/backtest/create.html`, `templates/trading/backtest/detail.html`) so backtests can be configured, executed, and visually inspected (KPI summary cards, equity/drawdown charts, trade log) in the browser.
  2. Enforce HTML5 `<input type="number">` `min`/`step` mathematical alignment (`Decimal(min) % Decimal(step) == 0`, matching defaults) and verify with:
     ```bash
     python -m unittest tests/test_form_widgets.py
     python manage.py check
     ```

### 4. Final Independent Quant & Causality Review
- **Worker**: `final-reviewer` | **Model**: `Gemini 4 Hydrogen Medium`
- **Skills to load**: `quant-analyst`, `backtesting-frameworks`, `risk-metrics-calculation`
- **Responsibilities**:
  1. Perform a **read-only** audit of the final `git diff`, `python -m unittest` test suite output, Stage A → Stage B → Stage C walk-forward summary metrics, and Web Backtest UI wiring (**never** re-read raw tick CSV/parquet history files).
  2. Audit specifically for: hidden lookahead bias, mid-price or optimistic intrabar fill bugs, curve-fitting across splits, missing `2024` validation or negative calendar-year sleeves, or Stage 3 lot sizing masking weak Stage 1/2 expectancy.
  3. Document the frozen strategy specification and validated parameter defaults in `docs/<name>_strategy.md` as the handoff contract for `algo-live-implementation`.

### 5. Swarm Worktree & Temporary Branch Cleanup (Mandatory)
- Once all worker changes are merged into the active working branch (e.g. `btc` or `main`), **always** terminate every worker with `swarm(action="kill")` so temporary worktrees are removed.
- Verify with `git worktree list` and `git branch` that no leftover `swarm-*` worktrees or temporary `swarm-*` branches remain; if any remain, remove them (`git worktree remove --force <path>` and `git branch -D <branch>`).
