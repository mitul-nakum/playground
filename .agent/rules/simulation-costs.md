# Simulation Cost & Spread Rule

When running or configuring trading algorithm simulations (CLI sweeps, ad-hoc tick simulations, or Web Backtest defaults):

1. **No Per-Lot Commission**: Set `commission_per_lot = 0.0` (do **not** apply `$7/lot` commission).
2. **Fixed `0.25` Spread**: Use a fixed `0.25` spread (in price/USD terms, e.g. `25` points on `0.01` point XAUUSD) for simulation cost modeling.
