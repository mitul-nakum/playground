"""Phase 2: FDAM MTF Entry Matrix across (Entry TF, HTF, MTF Filter Mode)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from runners.run_fdam_phase1_sweep import (
    build_htf_ema_series,
    load_1m_data,
    resample_with_subbars,
    simulate_fdam,
)

REPORT_CSV = Path("reports/fdam_phase2_mtf_matrix.csv")

ENTRY_TFS: list[tuple[str, int]] = [
    ("15m", 15),
    ("30m", 30),
    ("1H", 60),
    ("2H", 120),
]

HTF_TFS: list[tuple[str, int]] = [
    ("1H", 60),
    ("2H", 120),
    ("4H", 240),
    ("1D", 1440),
]


def build_htf_ema_trend_strict(
    df_htf: pd.DataFrame, htf_minutes: int, ema_len: int = 21
) -> list[tuple[pd.Timestamp, bool, bool]]:
    """Strictly causal closed-bar HTF: close > EMA(21) AND EMA rising (and inverse for short)."""
    alpha = 2.0 / (ema_len + 1.0)
    ema: float | None = None
    prev_ema: float | None = None
    offset = pd.Timedelta(minutes=htf_minutes)
    out: list[tuple[pd.Timestamp, bool, bool]] = []

    for dt, row in df_htf.iterrows():
        c = float(row["close"])
        prev_ema = ema
        ema = c if ema is None else alpha * c + (1.0 - alpha) * ema
        up = prev_ema is not None and ema > prev_ema and c > ema
        dn = prev_ema is not None and ema < prev_ema and c < ema
        out.append((dt + offset, up, dn))
    return out


def main() -> None:
    df_1m = load_1m_data()
    df_1m_2025 = df_1m.loc["2025-01-01":"2025-12-31"]
    df_1m_2026 = df_1m.loc["2026-01-01":"2026-12-31"]

    # Prebuild HTF series
    htf_cache: dict[tuple[str, str], list[tuple[pd.Timestamp, bool, bool]]] = {}
    for htf_name, htf_min in HTF_TFS:
        df_h_is, _ = resample_with_subbars(df_1m_2025, htf_min)
        df_h_oos, _ = resample_with_subbars(df_1m_2026, htf_min)
        htf_cache[("slope", f"{htf_name}_is")] = build_htf_ema_series(df_h_is, htf_min, 21)
        htf_cache[("slope", f"{htf_name}_oos")] = build_htf_ema_series(df_h_oos, htf_min, 21)
        htf_cache[("strict", f"{htf_name}_is")] = build_htf_ema_trend_strict(df_h_is, htf_min, 21)
        htf_cache[("strict", f"{htf_name}_oos")] = build_htf_ema_trend_strict(df_h_oos, htf_min, 21)

    rows: list[dict[str, Any]] = []
    for e_name, e_min in ENTRY_TFS:
        df_is, sb_is = resample_with_subbars(df_1m_2025, e_min)
        df_oos, sb_oos = resample_with_subbars(df_1m_2026, e_min)

        for htf_name, htf_min in HTF_TFS:
            if htf_min <= e_min:
                continue
            for mode in ("slope", "strict"):
                res_is = simulate_fdam(
                    df_is, sb_is, htf_series=htf_cache[(mode, f"{htf_name}_is")]
                )
                res_oos = simulate_fdam(
                    df_oos, sb_oos, htf_series=htf_cache[(mode, f"{htf_name}_oos")]
                )
                m_is, m_oos = res_is["metrics"], res_oos["metrics"]
                rows.append(
                    {
                        "entry_tf": e_name,
                        "htf": htf_name,
                        "mtf_mode": mode,
                        "is_trades": m_is["trades"],
                        "is_wr": m_is["win_rate"],
                        "is_pf": m_is["pf"],
                        "is_ret": m_is["ret_pct"],
                        "is_dd": m_is["max_dd_pct"],
                        "is_sharpe": m_is["sharpe"],
                        "oos_trades": m_oos["trades"],
                        "oos_wr": m_oos["win_rate"],
                        "oos_pf": m_oos["pf"],
                        "oos_ret": m_oos["ret_pct"],
                        "oos_dd": m_oos["max_dd_pct"],
                        "oos_sharpe": m_oos["sharpe"],
                    }
                )

    out_df = pd.DataFrame(rows).sort_values(by=["is_sharpe", "is_pf"], ascending=False)
    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(REPORT_CSV, index=False)
    print("\n=== FDAM Phase 2 MTF Entry Matrix (Sorted by 2025 IS Sharpe) ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
