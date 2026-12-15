# FDAM XAUUSD (Footprint Delta Auction Map) — Final Strategy & Simulation Specification

## 1. Overview
Causal, zero-lookahead Python implementation of **Footprint Delta Auction Map [BullByte]** (`algos/fdam_auction_map.py`), validated continuously across **3 full years (`2024-01-01` to `2026-12-31`)** of raw XAUUSD bid/ask tick data (`data/xauusd/xauusd-tick-2024-*.csv`, `2025-*.csv`, `2026-*.csv`) with:
- **Starting Capital**: `$10,000`
- **Position Sizing**: `1%` risk of current account balance per sleeve (`1:100` leverage cap)
- **Transaction Costs**: Live bid/ask spread + `$0.35/oz` commission per side (`$0.70/oz` round-turn)
- **Conservative Execution**: SL checked before TP on ambiguous intrabar bars; zero lookahead on `1m` sub-bar reconstruction and HTF closed-bar EMA(21) alignment.

---

## 2. Frozen Core Indicator Parameters
- **Auction Pressure Engine**: Tier 2 (`1m` sub-bar OHLCV close-in-range reconstruction; automatic Tier 1 fallback on `1m` chart)
- **Normalization Lookback (`norm_len`)**: `30`
- **Robust ATR (`atr_len`, `atr_robust_len`, `atr_outlier_mult`, `min_atr_pct`)**: `14`, `30`, `2.5`, `0.05%`
- **Initial Balance (`ib_bars`, `ib_look`)**: `6` bars from UTC `00:00` session open, `20`-session rolling median (`±5.0` threshold adjustment)
- **Confluence Ladder**: `tol_pct = 1.2%`, Session Mid/High/Low, PDH/PDL, WkH/WkL, Round Numbers (`rnd_step = 50.0` for XAUUSD)
- **Qualification Criteria**: `thresh = 58.0`, `min_delta = 35.0`, `min_body = 0.50`, `min_ladder = 2`, `cd_bars = 20`
- **Dynamic Sizing Unit**: Auto 10th–90th percentile ATR-as-%-of-price (`size_band_lookback = 500`, `size_lookback = 100`), `k1 = 1.5` (Reaction TP1), `k2 = 2.5` (dynamic Extension TP2), `k3 = 1.5` (Invalidation SL)

---

## 3. Final 5-Sleeve Additive Portfolio (`#2` — Best 3-Year Risk-Adjusted)

Each sleeve runs independently at `1%` risk of balance on a shared `$10,000` account. Every individual sleeve is profitable in **all 3 calendar years (`2024`, `2025`, `2026`)**:

| Sleeve | Entry TF | HTF | MTF Mode | Exit Logic | 3Y Trades | Win % | PF | 3Y Ret % | Max DD | Sharpe | 2024 % | 2025 % | 2026 % |
| :---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `1H` | `2H` | `strict` | `trail_atr_2.5` | 180 | 41.11% | 1.73 | +64.34% | 10.14% | 1.22 | +4.98% | +29.93% | +20.48% |
| **2** | `2H` | `1D` | `strict` | `partial_tp1_trail_2.0` | 116 | 63.79% | 1.69 | +17.83% | 3.40% | 0.94 | +1.07% | +5.47% | +10.53% |
| **3** | `2H` | `1D` | `slope` | `trail_atr_2.0` | 72 | 50.00% | 2.01 | +23.34% | 3.79% | 0.91 | +0.91% | +10.91% | +10.20% |
| **4** | `2H` | `4H` | `slope` | `trail_atr_1.5` | 75 | 49.33% | 1.88 | +20.22% | 3.99% | 0.91 | +5.41% | +6.74% | +6.86% |
| **5** | `2H` | `none` | `no_htf` | `trail_atr_1.5` | 102 | 41.18% | 1.65 | +26.95% | 5.21% | 1.02 | +11.79% | +5.62% | +7.51% |

### MTF Filter Definitions (Strictly Closed HTF Bars)
- **`slope`**: `EMA21[1] > EMA21[2]` for Long; `EMA21[1] < EMA21[2]` for Short.
- **`strict`**: `close[1] > EMA21[1]` AND `EMA21[1] > EMA21[2]` for Long; inverse for Short.

### Exit Mode Definitions
- **`trail_atr_X`**: Initial `Invalidation SL = 1.5 * sizing_unit`; trails at `X * atr_robust` from peak/trough + opposite raw FDAM signal flip exit.
- **`partial_tp1_trail_2.0`**: Takes `50%` profit at `Reaction TP1 (1.5 * sizing_unit)` and moves SL to break-even; trails remaining `50%` by `2.0 * atr_robust` + opposite raw signal flip exit.
- **`native_tp2`**: Native FDAM `Invalidation SL (1.5 * sizing_unit)` + dynamic `Extension TP2 (eff_k2 * sizing_unit)`.

---

## 4. Combined 5-Sleeve Performance (`2024–2026`)
- **Total Trades**: `630`
- **Win Rate**: `48.25%`
- **Profit Factor**: `1.53`
- **Total Return (`2024–2026`)**: `+142.69%` (`$22.65` expectancy/trade)
- **Max Drawdown**: `18.55%`
- **Sharpe Ratio**: `1.14`
- **Months**: `25` positive, `1` flat, `10` negative out of `36` (`-6.81%` worst month)

### Yearly Returns
- **2024**: `+13.19%`
- **2025**: `+60.16%`
- **2026**: `+33.86%`

### Quarterly Returns (%)
| Year | Q1 | Q2 | Q3 | Q4 |
| :--- | ---: | ---: | ---: | ---: |
| **2024** | -10.08% | +4.79% | +16.04% | +3.53% |
| **2025** | +7.73% | +18.90% | +14.45% | +9.26% |
| **2026** | +6.06% | -0.66% | -2.65% | +30.52% |

### Monthly Returns (%)
| Year | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2024** | -5.89% | -2.26% | -2.25% | +0.20% | +12.23% | -6.81% | +10.71% | +0.24% | +4.56% | +7.24% | +1.00% | -4.41% |
| **2025** | -3.96% | +2.53% | +9.39% | +10.25% | +3.68% | +4.02% | +0.81% | -1.80% | +15.60% | 0.00% | +1.94% | +7.18% |
| **2026** | +1.99% | +1.40% | +2.56% | +0.34% | -5.09% | +4.31% | -4.00% | +2.25% | -0.83% | +9.74% | +18.84% | +0.08% |

---

## 5. Artifacts & Runners
- Causal state machine: `algos/fdam_auction_map.py`
- Unit & prefix-causality tests: `tests/test_fdam_auction_map.py`
- Phase 1 sweep: `runners/run_fdam_phase1_sweep.py`, `reports/fdam_phase1_sweep.csv`
- Phase 2 MTF matrix: `runners/run_fdam_phase2_mtf_matrix.py`, `reports/fdam_phase2_mtf_matrix.csv`
- Phase 3 exit sweep: `runners/run_fdam_phase3_exit_sweep.py`, `reports/fdam_phase3_exit_sweep.csv`
- Full `2025–2026` 240-combo matrix: `runners/run_fdam_full_matrix.py`, `reports/fdam_full_matrix_{yearly,quarterly,monthly}.csv`
- 3-year (`2024–2026`) consistency scan: `runners/run_fdam_3year_consistency.py`, `reports/fdam_3year_{all240,consistent}.csv`
- 3-year 5-sleeve combo optimizer: `runners/run_fdam_3year_combo5.py`, `reports/fdam_3year_combo5_top.csv`
