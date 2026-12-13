"""Fast 6-month Combination Matrix Lab (Iteration 3: H2/H4, V0/V5/V6/V7)."""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from algos import get_algo
from algos.chop_indicators import CausalChopZone, CausalTTMSqueeze
from algos.volume_indicators import CausalRVOL, CausalSessionVWAP
from backtest.data import stream_ticks_to_ohlc
from backtest.runner import run_backtest
from runners.run_raw_renko_tf_sweep import _compute_metrics

DEFAULT_TIMEFRAMES: list[int] = [15, 30, 60, 120, 240]

MATRIX_VARIANTS: dict[str, str] = {
    "V0": "Raw Renko",
    "V8": "ONLY TTM Squeeze OFF",
    "V9": "ONLY Chop Zone Trending",
}

SYMBOL_FEES: dict[str, float] = {
    "xauusd": 0.35,
    "btcusd": 30.0,
}

BASE_RAW_KWARGS: dict[str, Any] = {
    "mode": "ATR",
    "modevalue": 14,
    "boxsize": 10.0,
    "source": "hl",
    "breakout_length": 1,
    "min_box_pct": 0.0,
    "tremalen": 34,
    "barcountwhip": 3,
    "thsreversal": 3.0,
    "thsreversal2": 1.5,
    "signal_mode": "botrend",
    "use_mtrend_gate": False,
    "exit_on_waitit": False,
    "risk_pct": 1.0,
    "size": 0.1,
}


def format_tf_label(tf_min: int) -> str:
    """Format timeframe in minutes as M15, M30, H1, H2, H4."""
    if tf_min < 60:
        return f"M{tf_min}"
    return f"H{tf_min // 60}"


def build_combo_id(tf_min: int, variant: str) -> str:
    """Build permanent Combo ID like H2-V0 or H4-V6."""
    return f"{format_tf_label(tf_min)}-{variant}"


def load_or_build_ohlc_cache(
    symbol: str,
    start: str,
    end: str,
    tf_min: int,
    csv_paths: Iterable[str | Path],
    cache_dir: str | Path = Path("data/cache"),
    rebuild_cache: bool = False,
) -> pd.DataFrame:
    """Load cached OHLCV bars for [start, end] or build from raw tick CSVs."""
    cache_path = Path(cache_dir) / f"{symbol}_{start}_{end}_{tf_min}m.csv"
    if cache_path.exists() and not rebuild_cache:
        df = pd.read_csv(cache_path, parse_dates=["datetime"])
        if not df.empty:
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            df.set_index("datetime", inplace=True)
        return df

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)

    frames: list[pd.DataFrame] = []
    for p in sorted(Path(x) for x in csv_paths):
        df_part = stream_ticks_to_ohlc(p, timeframe_minutes=tf_min)
        if not df_part.empty:
            df_part = df_part[(df_part.index >= start_ts) & (df_part.index < end_ts)]
            if not df_part.empty:
                frames.append(df_part)

    if frames:
        df = pd.concat(frames)
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index_label="datetime")
    return df


def _compute_ttm_squeeze_off_gate(df: pd.DataFrame) -> pd.Series:
    """Return True when TTM Squeeze is OFF (volatility expanded / tradable)."""
    sq = CausalTTMSqueeze(length=20, bb_mult=2.0, kc_mult=1.5)
    vals: list[bool] = []
    for row in df.itertuples(index=False):
        v = sq.update(float(row.high), float(row.low), float(row.close))
        vals.append(v is False)
    return pd.Series(vals, index=df.index, dtype="bool")


def _compute_rvol_gate(df: pd.DataFrame, window: int = 20, threshold: float = 1.2) -> pd.Series:
    """Return True when bar volume > threshold * SMA(window)."""
    rvol = CausalRVOL(window=window, threshold=threshold)
    vals = [rvol.update(float(v)) for v in df["volume"]]
    return pd.Series(vals, index=df.index, dtype="bool")


def _compute_session_vwap_bias(df: pd.DataFrame) -> pd.Series:
    """Return +1/-1/0 directional bias relative to Daily Session VWAP."""
    vwap = CausalSessionVWAP()
    vals: list[int] = []
    for dt, row in df.iterrows():
        vals.append(
            vwap.update(
                dt=pd.Timestamp(dt),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )
        )
    return pd.Series(vals, index=df.index, dtype="int64")
def _compute_chop_zone_trending_gate(df: pd.DataFrame) -> pd.Series:
    """Return True when Chop Zone is trending (|angle| >= 5.0 deg)."""
    cz = CausalChopZone(ema_period=34, range_period=30)
    vals: list[bool] = []
    for row in df.itertuples(index=False):
        v = cz.update(float(row.high), float(row.low), float(row.close))
        vals.append(v is True)
    return pd.Series(vals, index=df.index, dtype="bool")


def align_htf_renko_bias(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    ltf_min: int = 15,
    htf_min: int = 60,
) -> pd.Series:
    """Strictly causal HTF Renko botrend (+1/-1/0) aligned onto LTF bar close timestamps."""
    if ltf_df.empty or htf_df.empty:
        return pd.Series(0, index=ltf_df.index, dtype="int64")

    engine = get_algo(
        "renko_mtrend",
        mode="ATR",
        modevalue=14,
        boxsize=10.0,
        source="hl",
        tremalen=34,
        barcountwhip=3,
        thsreversal=3.0,
        thsreversal2=1.5,
        breakout_length=1,
        min_box_pct=0.0,
    )
    htf_vals: list[int] = []
    for dt, row in htf_df.iterrows():
        res = engine.update(
            dt=pd.Timestamp(dt),
            open_p=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
        )
        htf_vals.append(int(res.botrend))

    htf_close_ts = htf_df.index + pd.Timedelta(minutes=htf_min)
    htf_series = pd.Series(htf_vals, index=htf_close_ts, dtype="int64").sort_index()

    ltf_close_ts = ltf_df.index + pd.Timedelta(minutes=ltf_min)
    aligned = htf_series.reindex(ltf_close_ts, method="ffill").fillna(0).astype("int64")
    aligned.index = ltf_df.index
    return aligned


def compute_period_stats(equity_series: pd.Series) -> dict[str, Any]:
    """Compute calendar-year returns, Pos Mo, Worst Mo %, Best Mo %, and monthly series."""
    if equity_series.empty:
        return {
            "years": {},
            "pos_mo": "0/0",
            "worst_mo": 0.0,
            "best_mo": 0.0,
            "monthly_series": pd.Series(dtype="float64"),
        }

    eq = equity_series.sort_index()
    # Calendar-year compounded returns
    yr_labels = eq.index.strftime("%Y")
    years: dict[str, float] = {}
    prev_yr_end: float | None = None
    for yr in dict.fromkeys(yr_labels):
        y_eq = eq[yr_labels == yr]
        s_eq = prev_yr_end if prev_yr_end is not None else float(y_eq.iloc[0])
        e_eq = float(y_eq.iloc[-1])
        prev_yr_end = e_eq
        years[f"{yr} %"] = round(((e_eq - s_eq) / s_eq) * 100.0, 2) if s_eq > 0 else 0.0

    # Monthly compounded returns
    mo_labels = eq.index.strftime("%Y-%m")
    mo_rets: dict[str, float] = {}
    prev_mo_end: float | None = None
    for ym in dict.fromkeys(mo_labels):
        m_eq = eq[mo_labels == ym]
        s_eq = prev_mo_end if prev_mo_end is not None else float(m_eq.iloc[0])
        e_eq = float(m_eq.iloc[-1])
        prev_mo_end = e_eq
        mo_rets[ym] = round(((e_eq - s_eq) / s_eq) * 100.0, 2) if s_eq > 0 else 0.0

    mo_s = pd.Series(mo_rets, dtype="float64")
    pos_cnt = int((mo_s > 0).sum())
    tot_cnt = len(mo_s)
    return {
        "years": years,
        "pos_mo": f"{pos_cnt}/{tot_cnt}",
        "worst_mo": round(float(mo_s.min()), 2) if tot_cnt > 0 else 0.0,
        "best_mo": round(float(mo_s.max()), 2) if tot_cnt > 0 else 0.0,
        "monthly_series": mo_s,
    }


def _run_single_combo_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker function for executing a single (TF x Variant) combo."""
    base_df: pd.DataFrame = payload["base_df"]
    kwargs = dict(BASE_RAW_KWARGS)
    if payload["entry_gate"] is not None:
        kwargs["entry_gate"] = payload["entry_gate"]
    if payload.get("exit_gate") is not None:
        kwargs["exit_gate"] = payload["exit_gate"]
    if payload.get("htf_exit_only"):
        kwargs["htf_exit_only"] = True
    if payload["exit_on_waitit"]:
        kwargs["exit_on_waitit"] = True
    if payload["use_mtrend_gate"]:
        kwargs["use_mtrend_gate"] = True

    bt_res = run_backtest(
        base_df,
        commission_per_unit=payload["fee"],
        cash=payload["cash"],
        strategy_kwargs=kwargs,
    )
    m = _compute_metrics(bt_res["trades"], bt_res["equity_curve"], payload["cash"])
    period_stats = None
    if payload.get("monthly_stats"):
        ec = bt_res["equity_curve"]
        eq_s = (
            pd.Series([float(v) for _, v in ec], index=pd.DatetimeIndex([dt for dt, _ in ec]))
            if ec
            else pd.Series(dtype="float64")
        )
        period_stats = compute_period_stats(eq_s)
    return {
        "order_idx": payload["order_idx"],
        "tf": payload["tf"],
        "tf_label": payload["tf_label"],
        "var_key": payload["var_key"],
        "var_desc": payload["var_desc"],
        "metrics": m,
        "period_stats": period_stats,
    }


def run_matrix_lab(
    symbol: str = "xauusd",
    start: str = "2025-01-01",
    end: str = "2025-06-30",
    timeframes: list[int] | None = None,
    csv_paths: Iterable[str | Path] | None = None,
    cache_dir: str | Path = Path("data/cache"),
    report_dir: str | Path = Path("reports"),
    rebuild_cache: bool = False,
    commission_per_unit: float | None = None,
    fee_per_unit: float | None = None,
    cash: float = 10_000.0,
    workers: int | None = None,
    mtf: bool = False,
    mtf_ex: bool = False,
    volume: bool = False,
    volume_csv: str | Path | None = None,
    all_combos: bool = False,
    monthly_stats: bool = False,
    top_monthly: int = 5,
) -> pd.DataFrame:
    """Run all (Timeframe x Variant) combinations and save persistent matrix CSV."""
    tfs = timeframes or list(DEFAULT_TIMEFRAMES)
    if workers is None:
        workers = min(8, max(1, (os.cpu_count() or 1) - 2))

    if csv_paths is None:
        if volume and volume_csv is not None:
            paths = [Path(volume_csv)]
        else:
            paths = sorted(Path(f"data/{symbol}").glob("*.csv"))
    else:
        paths = list(csv_paths)

    default_fee = SYMBOL_FEES.get(symbol.lower(), 0.0)
    if fee_per_unit is not None:
        fee = float(fee_per_unit)
    elif commission_per_unit is not None:
        fee = float(commission_per_unit)
    else:
        fee = default_fee

    # Preload/cache all required base TFs in main process
    if mtf_ex or all_combos:
        needed_tfs = {5, 15, 30, 60, 120, 240}
    elif mtf:
        needed_tfs = {5, 15, 30, 60, 240}
    else:
        needed_tfs = set(tfs)
    ohlc_cache: dict[int, pd.DataFrame] = {}
    for tf in sorted(needed_tfs):
        ohlc_cache[tf] = load_or_build_ohlc_cache(
            symbol=symbol,
            start=start,
            end=end,
            tf_min=tf,
            csv_paths=paths,
            cache_dir=cache_dir,
            rebuild_cache=rebuild_cache,
        )

    tasks: list[dict[str, Any]] = []
    order_idx = 0
    if all_combos:
        seen_ids: set[str] = set()
        # 1. Standard variants across DEFAULT_TIMEFRAMES
        for tf in tfs:
            base_df = ohlc_cache[tf]
            tf_label = format_tf_label(tf)
            v8_gate = _compute_ttm_squeeze_off_gate(base_df)
            v9_gate = _compute_chop_zone_trending_gate(base_df)
            for var_key, var_desc in MATRIX_VARIANTS.items():
                cid = build_combo_id(tf, var_key)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                entry_gate = v8_gate if var_key == "V8" else (v9_gate if var_key == "V9" else None)
                tasks.append(
                    {
                        "order_idx": order_idx,
                        "tf": tf,
                        "tf_label": tf_label,
                        "var_key": var_key,
                        "var_desc": var_desc,
                        "base_df": base_df,
                        "entry_gate": entry_gate,
                        "exit_gate": None,
                        "htf_exit_only": False,
                        "exit_on_waitit": False,
                        "use_mtrend_gate": False,
                        "fee": fee,
                        "cash": cash,
                        "monthly_stats": monthly_stats,
                    }
                )
                order_idx += 1
        # 2. All 11 -EX MTF combos (plus M5-V0 if not yet seen)
        ex_specs: list[tuple[int, str, str, int | None, bool]] = [
            (5, "V0", "Raw Renko", None, False),
            (5, "MTF-H1-EX", "5m + H1 Renko Gate & Exit", 60, True),
            (5, "MTF-H4-EX", "5m + H4 Renko Gate & Exit", 240, True),
            (15, "MTF-H1-EX", "15m + H1 Renko Gate & Exit", 60, True),
            (15, "MTF-H2-EX", "15m + H2 Renko Gate & Exit", 120, True),
            (15, "MTF-H4-EX", "15m + H4 Renko Gate & Exit", 240, True),
            (30, "MTF-H1-EX", "30m + H1 Renko Gate & Exit", 60, True),
            (30, "MTF-H2-EX", "30m + H2 Renko Gate & Exit", 120, True),
            (30, "MTF-H4-EX", "30m + H4 Renko Gate & Exit", 240, True),
            (60, "MTF-H2-EX", "60m + H2 Renko Gate & Exit", 120, True),
            (60, "MTF-H4-EX", "60m + H4 Renko Gate & Exit", 240, True),
            (120, "MTF-H4-EX", "120m + H4 Renko Gate & Exit", 240, True),
        ]
        for ltf, var_key, var_desc, htf, htf_exit_only in ex_specs:
            cid = build_combo_id(ltf, var_key)
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            base_df = ohlc_cache[ltf]
            tf_label = format_tf_label(ltf)
            htf_bias = (
                align_htf_renko_bias(base_df, ohlc_cache[htf], ltf_min=ltf, htf_min=htf)
                if htf is not None
                else None
            )
            tasks.append(
                {
                    "order_idx": order_idx,
                    "tf": ltf,
                    "tf_label": tf_label,
                    "var_key": var_key,
                    "var_desc": var_desc,
                    "base_df": base_df,
                    "entry_gate": htf_bias,
                    "exit_gate": htf_bias if htf_exit_only else None,
                    "htf_exit_only": htf_exit_only,
                    "exit_on_waitit": False,
                    "use_mtrend_gate": False,
                    "fee": fee,
                    "cash": cash,
                    "monthly_stats": monthly_stats,
                }
            )
            order_idx += 1
    elif mtf or mtf_ex:
        if mtf_ex:
            mtf_specs: list[tuple[int, str, str, int | None, bool]] = [
                (5, "V0", "Raw Renko", None, False),
                (5, "MTF-H1-EX", "5m + H1 Renko Gate & Exit", 60, True),
                (5, "MTF-H4-EX", "5m + H4 Renko Gate & Exit", 240, True),
                (15, "V0", "Raw Renko", None, False),
                (15, "MTF-H1-EX", "15m + H1 Renko Gate & Exit", 60, True),
                (15, "MTF-H2-EX", "15m + H2 Renko Gate & Exit", 120, True),
                (15, "MTF-H4-EX", "15m + H4 Renko Gate & Exit", 240, True),
                (30, "V0", "Raw Renko", None, False),
                (30, "MTF-H1-EX", "30m + H1 Renko Gate & Exit", 60, True),
                (30, "MTF-H2-EX", "30m + H2 Renko Gate & Exit", 120, True),
                (30, "MTF-H4-EX", "30m + H4 Renko Gate & Exit", 240, True),
                (60, "V0", "Raw Renko", None, False),
                (60, "MTF-H2-EX", "60m + H2 Renko Gate & Exit", 120, True),
                (60, "MTF-H4-EX", "60m + H4 Renko Gate & Exit", 240, True),
                (120, "V0", "Raw Renko", None, False),
                (120, "MTF-H4-EX", "120m + H4 Renko Gate & Exit", 240, True),
            ]
        else:
            mtf_specs = [
                (5, "V0", "Raw Renko", None, False),
                (5, "MTF-H1", "5m + H1 Renko Gate", 60, False),
                (5, "MTF-H4", "5m + H4 Renko Gate", 240, False),
                (15, "V0", "Raw Renko", None, False),
                (15, "MTF-H1", "15m + H1 Renko Gate", 60, False),
                (15, "MTF-H4", "15m + H4 Renko Gate", 240, False),
                (15, "MTF-H4-EX", "15m + H4 Renko Gate & Exit", 240, True),
                (30, "V0", "Raw Renko", None, False),
                (30, "MTF-H4", "30m + H4 Renko Gate", 240, False),
                (30, "MTF-H4-EX", "30m + H4 Renko Gate & Exit", 240, True),
                (60, "V0", "Raw Renko", None, False),
                (60, "MTF-H4", "60m + H4 Renko Gate", 240, False),
                (60, "MTF-H4-EX", "60m + H4 Renko Gate & Exit", 240, True),
            ]
        for ltf, var_key, var_desc, htf, htf_exit_only in mtf_specs:
            base_df = ohlc_cache[ltf]
            tf_label = format_tf_label(ltf)
            htf_bias = (
                align_htf_renko_bias(base_df, ohlc_cache[htf], ltf_min=ltf, htf_min=htf)
                if htf is not None
                else None
            )
            tasks.append(
                {
                    "order_idx": order_idx,
                    "tf": ltf,
                    "tf_label": tf_label,
                    "var_key": var_key,
                    "var_desc": var_desc,
                    "base_df": base_df,
                    "entry_gate": htf_bias,
                    "exit_gate": htf_bias if htf_exit_only else None,
                    "htf_exit_only": htf_exit_only,
                    "exit_on_waitit": False,
                    "use_mtrend_gate": False,
                    "fee": fee,
                    "cash": cash,
                }
            )
            order_idx += 1
    else:
        variants_map = (
            {
                "V0": "Raw Renko",
                "V10": "ONLY RVOL > 1.2x SMA20",
                "V11": "ONLY Session VWAP",
            }
            if volume
            else MATRIX_VARIANTS
        )
        for tf in tfs:
            base_df = ohlc_cache[tf]
            tf_label = format_tf_label(tf)
            if volume:
                v10_gate = _compute_rvol_gate(base_df, window=20, threshold=1.2)
                v11_bias = _compute_session_vwap_bias(base_df)
            else:
                v8_gate = _compute_ttm_squeeze_off_gate(base_df)
                v9_gate = _compute_chop_zone_trending_gate(base_df)

            for var_key, var_desc in variants_map.items():
                entry_gate = None
                if var_key == "V8":
                    entry_gate = v8_gate
                elif var_key == "V9":
                    entry_gate = v9_gate
                elif var_key == "V10":
                    entry_gate = v10_gate
                elif var_key == "V11":
                    entry_gate = v11_bias

                tasks.append(
                    {
                        "order_idx": order_idx,
                        "tf": tf,
                        "tf_label": tf_label,
                        "var_key": var_key,
                        "var_desc": var_desc,
                        "base_df": base_df,
                        "entry_gate": entry_gate,
                        "exit_on_waitit": False,
                        "use_mtrend_gate": False,
                        "fee": fee,
                        "cash": cash,
                    }
                )
                order_idx += 1

    if workers <= 1:
        raw_results = [_run_single_combo_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            raw_results = list(executor.map(_run_single_combo_task, tasks))

    raw_results.sort(key=lambda r: r["order_idx"])

    rows: list[dict[str, Any]] = []
    v0_pf_by_tf: dict[int, float] = {}
    monthly_by_cid: dict[str, pd.Series] = {}
    for res in raw_results:
        tf = res["tf"]
        var_key = res["var_key"]
        m = res["metrics"]
        if var_key == "V0":
            v0_pf_by_tf[tf] = m["pf"]
        delta_pf = m["pf"] - v0_pf_by_tf.get(tf, 0.0)
        cid = build_combo_id(tf, var_key)

        row_dict: dict[str, Any] = {
            "Combo ID": cid,
            "TF": res["tf_label"],
            "Variant": f"{var_key}: {res['var_desc']}",
            "Return %": round(m["return_pct"], 2),
            "Trades": int(m["trades"]),
            "Win Rate %": round(m["win_rate"], 2),
            "PF": round(m["pf"], 2),
            "Max DD %": round(m["max_dd"], 2),
            "Sharpe": round(m["sharpe"], 2),
            "Delta PF vs V0": round(delta_pf, 2),
        }
        ps = res.get("period_stats")
        if ps is not None:
            row_dict.update(ps["years"])
            row_dict["Pos Mo"] = ps["pos_mo"]
            row_dict["Worst Mo %"] = ps["worst_mo"]
            monthly_by_cid[cid] = ps["monthly_series"]
        rows.append(row_dict)

    matrix_df = pd.DataFrame(rows)
    if monthly_stats and not matrix_df.empty:
        matrix_df = matrix_df.sort_values("Sharpe", ascending=False).reset_index(drop=True)

    if all_combos:
        prefix = "matrix_all"
    elif volume:
        prefix = "matrix_volume"
    elif mtf_ex:
        prefix = "matrix_mtf_ex"
    elif mtf:
        prefix = "matrix_mtf"
    else:
        prefix = "matrix_squeeze_chopzone"
    if abs(fee - default_fee) > 1e-12:
        out_name = f"{prefix}_{start}_{end}_fee{fee}.csv"
    else:
        out_name = f"{prefix}_{start}_{end}.csv"
    out_path = Path(report_dir) / symbol / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    matrix_df.to_csv(out_path, index=False)

    if monthly_stats and monthly_by_cid:
        eligible = matrix_df[matrix_df["Trades"] >= 50]
        if eligible.empty:
            eligible = matrix_df
        top_cids = list(eligible.head(top_monthly)["Combo ID"])
        top_df = pd.DataFrame({cid: monthly_by_cid[cid] for cid in top_cids if cid in monthly_by_cid})
        top_name = f"{prefix}_top_monthly_{start}_{end}" + (f"_fee{fee}.csv" if abs(fee - default_fee) > 1e-12 else ".csv")
        top_df.to_csv(Path(report_dir) / symbol / top_name, index_label="Month")

    return matrix_df


def main() -> None:
    default_workers = min(8, max(1, (os.cpu_count() or 1) - 2))
    parser = argparse.ArgumentParser(description="Run 6-month Combination Matrix Lab.")
    parser.add_argument("--symbol", default="xauusd", help="Symbol (e.g. xauusd, btcusd)")
    parser.add_argument("--start", default="2025-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-06-30", help="End date (YYYY-MM-DD)")
    parser.add_argument("--timeframes", default="15,30,60,120,240", help="Comma-separated TFs in minutes")
    parser.add_argument("--rebuild-cache", action="store_true", help="Force rebuild OHLCV cache")
    parser.add_argument("--workers", type=int, default=default_workers, help="Number of parallel worker processes")
    parser.add_argument("--fee", type=float, default=None, help="Per-unit fee per side (defaults to symbol standard)")
    parser.add_argument("--mtf", action="store_true", help="Run MTF Renko directional gate matrix")
    parser.add_argument("--mtf-ex", action="store_true", help="Run full HTF-Exit (-EX) MTF matrix")
    parser.add_argument("--volume", action="store_true", help="Run Volume Surge (V10) & Session VWAP (V11) matrix")
    parser.add_argument("--volume-csv", default=None, help="Optional path to volume-enabled CSV")
    parser.add_argument("--all-combos", action="store_true", help="Run all standard + all -EX MTF combos")
    parser.add_argument("--monthly-stats", action="store_true", help="Include yearly & monthly consistency stats")
    parser.add_argument("--top-monthly", type=int, default=5, help="Number of top strategies for monthly table")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tfs = [int(x.strip()) for x in args.timeframes.split(",") if x.strip()]
    df = run_matrix_lab(
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        timeframes=tfs,
        rebuild_cache=args.rebuild_cache,
        workers=args.workers,
        fee_per_unit=args.fee,
        mtf=args.mtf,
        mtf_ex=args.mtf_ex,
        volume=args.volume,
        volume_csv=args.volume_csv,
        all_combos=args.all_combos,
        monthly_stats=args.monthly_stats,
        top_monthly=args.top_monthly,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n=== {args.symbol.upper()} Combination Matrix ({args.start} to {args.end}) [workers={args.workers}, {elapsed:.2f}s] ===")
    print(df.to_string(index=False))

    if args.monthly_stats:
        prefix = "matrix_all" if args.all_combos else "matrix_squeeze_chopzone"
        top_path = Path("reports") / args.symbol / f"{prefix}_top_monthly_{args.start}_{args.end}.csv"
        if top_path.exists():
            print(f"\n=== Top {args.top_monthly} Monthly Returns (YYYY-MM) ===")
            print(pd.read_csv(top_path).to_string(index=False))


if __name__ == "__main__":
    main()
