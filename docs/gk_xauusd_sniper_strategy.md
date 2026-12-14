# GK XAUUSD Sniper Adaptive — Strategy & Simulation Specification

## 1. Overview
Causal, zero-lookahead Python implementation of **GK XAUUSD Sniper Adaptive** (`algos/gk_xauusd_sniper.py`), validated on raw XAUUSD tick data (`data/xauusd/xauusd-tick-2025-*.csv` in-sample and `data/xauusd/xauusd-tick-2026-*.csv` out-of-sample) with `$10,000` starting capital, `1%` risk per trade (`1:100` leverage), and `$0.35/oz` commission per side.

## 2. Core Parameters (Frozen)
- **Main ZLEMA (`main_len`)**: `25`
- **Fast ZLEMA (`fast_len`)**: `9`
- **EMA Bias (`ema_bias_len`)**: `200`
- **ATR (`atr_len`)**: `14` (Wilder RMA)
- **Structure / Slope / Pullback**: `structure_lookback = 5`, `slope_lookback = 2`, `pullback_window = 2`
- **Thresholds**: `min_body_atr = 0.18`, `min_slope_atr = 0.08`, `min_sep_atr = 0.08`, `max_stretch_atr = 1.25`, `chop_thresh_atr = 0.16`, `score_to_print = 3`
- **Exit (`Phase 3 Winner`)**: `trail_atr_2.5` (`2.5 * ATR` trailing stop from peak/trough + opposite `GK BUY/SELL` flip exit)

## 3. Validation Summary

### Single-Sleeve Top Winner (`2H + 1D HTF + trail_atr_2.5`)
- **2025 In-Sample**: `+27.12%` Return | `36` Trades | `58.33%` Win Rate | `3.08` PF | `3.97%` MaxDD | `4.20` Sharpe
- **2026 Out-of-Sample**: `+33.16%` Return | `37` Trades | `56.76%` Win Rate | `3.85` PF | `3.03%` MaxDD | `4.59` Sharpe

### 5-Sleeve Additive Portfolio (`15m+4H`, `15m+1D`, `30m+1D`, `1H+1D`, `2H+1D` @ `1%` risk each)
- **2025 In-Sample**: `+114.98%` Return | `21.68%` MaxDD | `2.30` Sharpe
- **2026 Out-of-Sample**: `+125.81%` Return | `15.54%` MaxDD | `2.61` Sharpe

## 4. Artifacts & Runners
- Algo state machine: `algos/gk_xauusd_sniper.py`
- Unit & prefix-causality tests: `tests/test_gk_xauusd_sniper.py`
- Phase 1 sweep & verification chart: `runners/run_gk_phase1_sweep.py`, `reports/gk_phase1_verification.html`
- Phase 2 MTF matrix: `runners/run_gk_phase2_mtf_matrix.py`, `reports/gk_phase2_mtf_matrix.csv`
- Phase 3 exit sweep: `runners/run_gk_phase3_exit_sweep.py`, `reports/gk_phase3_exit_sweep.csv`
- 2026 OOS all-combos matrix: `reports/gk_2026_oos_all_combos.csv`
