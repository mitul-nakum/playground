# Renko (`renko_mtrend`) — Final Production Integration Specification

This document defines the exact, verified specification for integrating the **Renko MTF & Macro Portfolio** into a live or production trading setup. All numbers and rules below are verified on **36 months of XAUUSD raw-tick Bid/Ask data (`2024-01-02` to `2026-12-11`)** with real spread fills.

---

## 1. Core Renko Engine (`RenkoMtrendState`)

Each timeframe (`30m`, `60m`, `120m`, `240m`) runs an independent instance of `RenkoMtrendState` (`algos/renko_mtrend.py`) with **locked raw parameters**:

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `mode` | `"ATR"` | Brick sizing mode |
| `modevalue` | `14` | ATR period |
| `boxsize` | `10.0` | Fallback fixed box size |
| `source` | `"hl"` | High/Low brick source |
| `tremalen` | `34` | Trend EMA length |
| `barcountwhip` | `3` | Whipsaw bar count |
| `thsreversal` | `3.0` | Primary reversal threshold |
| `thsreversal2` | `1.5` | Secondary reversal threshold |
| `breakout_length` | `1` | Pure raw 1-brick breakout |
| `min_box_pct` | `0.0` | Pure ATR (no minimum percentage floor) |

**Outputs used per closed bar:**
- `res.set_a == 1`: Bullish entry trigger (`LONG`)
- `res.set_b == 1`: Bearish entry trigger (`SHORT`)
- `res.botrend` (`+1` / `-1` / `0`): Current Renko trend state
- `res.box`: Current ATR Renko brick size (used for position sizing)

---

## 2. Bar Construction & Strict Causality Order

1. **Bar Price Source:** Construct UTC-aligned OHLC bars from tick mid-price: `mid = (bid + ask) / 2.0`.
2. **Bar Finalization:** Finalize a timeframe bucket strictly when a tick arrives with timestamp `>= bucket_start + tf_ms` (zero lookahead into in-progress bars).
3. **Simultaneous Boundary Order:** When multiple timeframes close on the same tick, **always** evaluate in strictly descending timeframe order:
   ```text
   1440m (1D) -> 240m (H4) -> 120m (H2) -> 60m (H1) -> 30m (M30)
   ```
   This guarantees daily EMA bias and HTF Renko states (`H4`, `H2`) are updated **before** lower-timeframe (`H2`, `H1`, `M30`) entry/exit logic runs.
4. **Execution Price (Real Bid/Ask):**
   - **Long Entry / Short Exit:** fill at current tick `ask` (+ optional slippage).
   - **Short Entry / Long Exit:** fill at current tick `bid` (- optional slippage).

---

## 3. Position Sizing Rule

For each bot independently (`risk_pct = 1.0%` per trade):

```python
risk_amount = equity * (risk_pct / 100.0)
stop_dist = max(2.0 * float(res.box), 1e-6)
raw_size = risk_amount / stop_dist
max_affordable = (equity * 0.95) / float(close_p)
order_size = round(min(raw_size, max_affordable), 6)
```

- When running **Additive (`1.0x` per bot)** on a single account, each bot sizes off its own `1.0%` risk budget (total concurrent risk scales up to `N%` when all `N` bots are in the same direction).
- When running **Equal-Weight (`1/N` per bot)**, scale each bot's risk by `1.0 / N` so total portfolio risk remains `1.0%`.

---

## 4. Causal Filter Modules

### A. Daily Macro Bias (`CausalEMA` on `1440m` / `1D` Close)
- Standard EMA: `alpha = 2.0 / (period + 1.0)`.
- Warmup: returns `None` (`bias = 0`) while `bar_count < period`.
- Once warmed up: `bias = +1` if `close > ema`, `-1` if `close < ema`.
- **Entry-only gate:**
  - Allow `LONG` entry only if `bias == +1`.
  - Allow `SHORT` entry only if `bias == -1`.
  - **Never block exits** — open positions still close normally on their exit rule even if `bias` flips or is `0`.
- Periods used: `50` (`EMA50`) and `200` (`EMA200`).

### B. Chop Zone (`CausalChopZone(ema_period=34, range_period=30)`)
- Computes `EMA(close, 34)` and rolling `hl_range = max(high, 30) - min(low, 30)`.
- Warmup: returns `None` (`False`) while `bar_count < 34`.
- Normalized slope & angle:
  ```python
  norm_slope = (ema - prev_ema) / hl_range
  angle_deg = math.degrees(math.atan(norm_slope * 10.0))
  is_trending = abs(angle_deg) >= 5.0
  ```
- **Entry-only gate:** Allow new entries only when `is_trending is True`.

---

## 5. Strategy Definitions (All 6 Production Bots)

### Group A: MTF HTF-Exit Bots (`-EX` = Ignore LTF exits, exit ONLY on HTF Renko flip)
| Bot ID | Entry TF | Gate & Exit HTF | 1D Macro Gate | Entry Rule | Exit Rule |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `H1-MTF-H2-EX` | `60m` | `120m` (`H2`) | None | `H1.set_a == 1` & `H2.botrend == +1` (Long)<br>`H1.set_b == 1` & `H2.botrend == -1` (Short) | Close Long when `H2.botrend <= 0`<br>Close Short when `H2.botrend >= 0` |
| `H1-MTF-H2-EX-EMA50` | `60m` | `120m` (`H2`) | `1D EMA50` | Same as above + `ema50_bias == direction` | Same (`H2.botrend` flip) |
| `H1-MTF-H2-EX-EMA200` | `60m` | `120m` (`H2`) | `1D EMA200` | Same as above + `ema200_bias == direction` | Same (`H2.botrend` flip) |
| `H1-MTF-H4-EX-EMA50` | `60m` | `240m` (`H4`) | `1D EMA50` | `H1.set_a == 1` & `H4.botrend == +1` & `ema50 == +1` (Long)<br>`H1.set_b == 1` & `H4.botrend == -1` & `ema50 == -1` (Short) | Close Long when `H4.botrend <= 0`<br>Close Short when `H4.botrend >= 0` |

> **Note on `-EX` Bots:** Do **not** flip directly on an HTF exit bar. Close cleanly on `exit_gate`, then wait for the next aligned `H1` (`set_a`/`set_b`) trigger.

### Group B: Same-Timeframe `H2` ChopZone Bots
| Bot ID | TF | Chop Filter | 1D Macro Gate | Entry Rule | Exit / Flip Rule |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `H2-V9` | `120m` | `ChopZone(34, 30)` | None | `H2.set_a == 1` & `cz_trending` (Long)<br>`H2.set_b == 1` & `cz_trending` (Short) | Close on opposite `H2.botrend` flip; immediately re-enter opposite side only if `set_a`/`set_b == 1` and `cz_trending` |
| `H2-V9-EMA50` | `120m` | `ChopZone(34, 30)` | `1D EMA50` | Same as above + `ema50_bias == direction` | Close on opposite `H2.botrend` flip; re-enter opposite side only if `cz_trending` and `ema50_bias` matches |

---

## 6. Verified Benchmark & Portfolio Presets (XAUUSD `2024-01-02` to `2026-12-11`)

### Standalone Bots (`1.0%` risk)
- `H1-MTF-H2-EX`: **+72.59%** | 199 trades | WR **44.22%** | PF **1.66** | Max DD **9.19%** | Sharpe **1.37**
- `H1-MTF-H2-EX-EMA50`: **+60.65%** | 115 trades | WR **45.22%** | PF **1.89** | Max DD **7.09%** | Sharpe **1.45**
- `H1-MTF-H2-EX-EMA200`: **+50.40%** | 89 trades | WR **44.94%** | PF **1.95** | Max DD **9.86%** | Sharpe **1.36**
- `H2-V9`: **+51.09%** | 262 trades | WR **42.37%** | PF **1.41** | Max DD **10.55%** | Sharpe **1.15**
- `H2-V9-EMA50`: **+55.09%** | 119 trades | WR **47.90%** | PF **1.95** | Max DD **10.26%** | Sharpe **1.60**
- `H1-MTF-H4-EX-EMA50`: **+59.45%** | 95 trades | WR **48.42%** | PF **2.04** | Max DD **10.73%** | Sharpe **1.25**

### Recommended Live Portfolio Configurations
| Preset | Bots Included | Sizing | Return % | Max DD % | Calmar | Sharpe | Win Rate % |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Max Return (`ALL-6 Additive`)** | All 6 bots | `1.0%` each | **+1041.86%** | 27.63% | 4.66 | 1.49 | 44.82% |
| **Best Calmar (`5-Bot Additive`)** | All except `H1-MTF-H4-EX-EMA50` | `1.0%` each | **+691.43%** | 21.49% | **4.75** | 1.46 | — |
| **Balanced (`3-Bot Additive`)** | `H1-MTF-H2-EX + H1-MTF-H2-EX-EMA50 + H2-V9-EMA50` | `1.0%` each | **+304.99%** | **14.51%** | 4.19 | **1.52** | — |
| **Prop / Ultra-Low DD (`ALL-6 Equal`)** | All 6 bots | `1/6` (`0.167%` each) | **+59.18%** | **4.90%** | 3.49 | 1.49 | 44.82% |

---

## 7. Reference Implementation & Verification

- **Renko Algorithm:** `algos/renko_mtrend.py` (`RenkoMtrendState`)
- **Chop Indicators:** `algos/chop_indicators.py` (`CausalChopZone`, `CausalTTMSqueeze`)
- **Tick Replay Engine:** `backtest/tick_replay.py` (`CausalEMA`, `TickReplayEngine`, `replay_ticks_from_csv`)
- **Portfolio Combiner:** `runners/run_portfolio_lab.py` (`combine_equity_curves`, `evaluate_portfolio_combos`)
- **CLI Runner:** `runners/run_tick_replay.py`
- **Full Report:** `reports/xauusd/h2_macro_combined_report_2024-01-02_2026-12-11.md`

### Verification Commands
```bash
# Run full unit test suite (40 tests)
.venv/bin/python -m pytest tests/ -q

# Re-run full 36-month XAUUSD raw-tick replay with monthly, diagnostics, and portfolio ranking
.venv/bin/python -m runners.run_tick_replay --symbol xauusd --h2-macro --monthly --diagnostics --combine
```
