# GK XAUUSD Sniper Adaptive — Final Strategy & Simulation Specification

## 1. Overview
Causal, zero-lookahead Python implementation of **GK XAUUSD Sniper Adaptive** (`algos/gk_xauusd_sniper.py`), validated continuously across **3 full years (`2024-01-01` to `2026-12-11`)** on raw XAUUSD tick data (`data/xauusd/xauusd-tick-2024-*.csv`, `2025-*.csv`, `2026-*.csv`) with:
- **Starting Capital**: `$10,000` (or `100,000` cents)
- **Position Sizing**: `1%` risk of current account balance per sleeve (`1:100` leverage)
- **Transaction Costs**: `$0.35/oz` commission per side (`$0.70/oz` round-turn)

## 2. Core Parameters (Frozen)
- **Main ZLEMA (`main_len`)**: `25`
- **Fast ZLEMA (`fast_len`)**: `9`
- **EMA Bias (`ema_bias_len`)**: `200`
- **ATR (`atr_len`)**: `14` (Wilder RMA)
- **Structure / Slope / Pullback**: `structure_lookback = 5`, `slope_lookback = 2`, `pullback_window = 2`
- **Thresholds**: `min_body_atr = 0.18`, `min_slope_atr = 0.08`, `min_sep_atr = 0.08`, `max_stretch_atr = 1.25`, `chop_thresh_atr = 0.16`, `score_to_print = 3`

## 3. Final 5-Sleeve 3-Year-Consistent Portfolio (`2024–2026`)
Selected from a 120-combination 3-year consistency scan (`runners/run_gk_3year_consistency.py`) requiring positive returns in **every calendar year (`2024`, `2025`, `2026`)**:

| Sleeve | Entry TF | HTF | Exit Logic | 3Y Trades | Win % | PF | 3Y Ret % | Max DD | Sharpe | 2024 % | 2025 % | 2026 % |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `2H` | `none` | `trail_atr_2.5` | 364 | 40.93% | 1.43 | +84.15% | 12.93% | 2.22 | +2.50% | +43.99% | +24.77% |
| **2** | `4H` | `none` | `trail_atr_2.0` | 196 | 37.76% | 1.31 | +25.19% | 9.44% | 1.85 | +12.81% | +1.27% | +9.59% |
| **3** | `1H` | `4H` | `trail_atr_3.0` | 105 | 41.90% | 1.59 | +30.91% | 6.30% | 1.10 | +6.03% | +5.70% | +16.81% |
| **4** | `1H` | `2H` | `trail_atr_2.0` | 46 | 52.17% | 2.20 | +13.52% | 2.91% | 1.07 | +6.78% | +3.51% | +2.71% |
| **5** | `1H` | `none` | `trail_atr_1.5` | 762 | 37.80% | 1.09 | +22.19% | 14.41% | 0.58 | +8.51% | +5.49% | +6.75% |

### Combined 5-Sleeve 3-Year Performance (`2024–2026`)
- **Total Return**: `+175.96%` (`2024: +36.63%` | `2025: +45.57%` | `2026: +38.75%`)
- **Max Drawdown**: `18.67%`
- **Sharpe Ratio**: `1.28`
- **Months**: `23` positive, `13` negative out of `36` (`-13.26%` worst month)

## 4. Artifacts & Runners
- Algo state machine: `algos/gk_xauusd_sniper.py`
- Unit & prefix-causality tests: `tests/test_gk_xauusd_sniper.py`
- 3-year consistency & portfolio finder: `runners/run_gk_3year_consistency.py`, `reports/gk_3year_consistent.csv`, `reports/gk_3year_combo_top.csv`
- Unified 3-algo single-account runner: `runners/run_combined_3algos.py`
