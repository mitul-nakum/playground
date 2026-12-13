"""Backtrader Strategy wrapper and simulation runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import backtrader as bt
import pandas as pd

from algos import get_algo, list_algos
from algos.mtf_regime import CausalHTFAggregator
from backtest.data import DEFAULT_DATA_PATH, stream_ticks_to_ohlc
from backtest.report import DEFAULT_REPORT_PATH, generate_html_report


class RenkoMtrendStrategy(bt.Strategy):
    """Backtrader strategy executing on signals from a registered causal algo."""

    params = dict(
        algo_name="renko_mtrend",
        mode="ATR",
        modevalue=14,
        boxsize=10.0,
        source="hl",
        tremalen=34,
        barcountwhip=3,
        thsreversal=3.0,
        thsreversal2=1.5,
        breakout_length=2,
        signal_mode="breakout",
        size=0.1,
        risk_pct=1.0,
        require_mtrend=True,
        require_waitit_zero=True,
        stop_mode="tsl",
        partial_tp_boxes=0.0,
        partial_tp_frac=0.5,
        trail_after_tp=False,
        sideways_mode="off",
        sideways_threshold=65,
        sideways_risk_pct=0.25,
        min_box_pct=0.006,
        hard_stop_boxes=3.0,
        max_entry_adx=0.0,
        be_trigger_boxes=0.0,
        be_offset_boxes=0.15,
        exit_on_waitit=True,
        exit_on_botrend_flip=False,
        veto_sideways_entries=False,
        require_botrend_confluence=False,
        entry_mode="botrend_mtf",
        mtf_mode="htf_er_bias",
        htf_minutes=60,
        er_threshold=0.28,
    )

    def __init__(self) -> None:
        self.engine = get_algo(
            self.p.algo_name,
            mode=self.p.mode,
            modevalue=self.p.modevalue,
            boxsize=self.p.boxsize,
            source=self.p.source,
            tremalen=self.p.tremalen,
            barcountwhip=self.p.barcountwhip,
            thsreversal=self.p.thsreversal,
            thsreversal2=self.p.thsreversal2,
            breakout_length=self.p.breakout_length,
            min_box_pct=self.p.min_box_pct,
        )
        self.mtf_aggregator = CausalHTFAggregator(
            htf_minutes=self.p.htf_minutes,
            er_threshold=self.p.er_threshold,
        )
        self.results: list[Any] = []
        self.regime_history: list[Any] = []
        self.mtf_bias_history: list[int] = []
        self.trades_log: list[dict] = []
        self._last_exit_reason: str = "other"
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []
        self._trade_seq = 0
        self._entry_price: float = 0.0
        self._partial_taken: bool = False
        self._best_price: float = 0.0
        self._active_regime: str = "trend"
        self._sw_sl: float = 0.0
        self._sw_tp: float = 0.0
        self._entry_box: float = 0.0

    def _compute_order_size(self, res: Any) -> float:
        """Compute position size risking risk_pct% of equity over 2*box, capped by 95% equity."""
        if self.p.risk_pct <= 0:
            return float(self.p.size)
        equity = max(float(self.broker.getvalue()), 0.0)
        if equity <= 0 or res.close <= 0:
            return 0.0
        risk_amount = equity * (float(self.p.risk_pct) / 100.0)
        stop_dist = max(2.0 * float(res.box), 1e-6)
        raw_size = risk_amount / stop_dist
        max_affordable = (equity * 0.95) / float(res.close)
        return round(min(raw_size, max_affordable), 6)

    def next(self) -> None:
        dt = pd.Timestamp(self.data.datetime.datetime(0), tz="UTC")
        res = self.engine.update(
            dt=dt,
            open_p=float(self.data.open[0]),
            high=float(self.data.high[0]),
            low=float(self.data.low[0]),
            close=float(self.data.close[0]),
            volume=float(self.data.volume[0]),
        )
        mtf_snap = self.mtf_aggregator.update(dt, res.open, res.high, res.low, res.close, res.volume)
        self.results.append(res)
        self.mtf_bias_history.append(mtf_snap.htf_trend_bias)
        self.equity_curve.append((dt, float(self.broker.getvalue())))

        # Manage active Strategy A (sideways mean-reversion) trade first
        if self.position.size != 0 and self._active_regime == "sideways":
            if self.position.size > 0:
                if res.low <= self._sw_sl or res.high >= self._sw_tp or regime.range_breakout_active:
                    self.close()
            else:
                if res.high >= self._sw_sl or res.low <= self._sw_tp or regime.range_breakout_active:
                    self.close()
            return

        if self.p.entry_mode in ("botrend_adx", "botrend_mtf"):
            buy_sig = res.set_a == 1
            sell_sig = res.set_b == 1
        elif self.p.entry_mode == "mtrend_pullback":
            buy_sig = res.mtrend == 1 and res.set_a == 1
            sell_sig = res.mtrend == -1 and res.set_b == 1
        elif self.p.signal_mode == "breakout":
            buy_sig = res.set_a == 1
            sell_sig = res.set_b == 1
        else:
            buy_sig = res.mtrend_change == 1
            sell_sig = res.mtrend_change == -1

        sideways_blocked = (
            self.p.veto_sideways_entries or self.p.sideways_mode in ("block", "strategy_a")
        ) and regime.is_sideways
        if self.p.mtf_mode == "fast_er":
            sideways_blocked = mtf_snap.ltf.is_sideways
        elif self.p.mtf_mode == "htf_er":
            sideways_blocked = mtf_snap.htf_is_sideways
        elif self.p.mtf_mode == "htf_er_bias":
            sideways_blocked = mtf_snap.htf_is_sideways
        elif self.p.mtf_mode == "htf_and_ltf_er":
            sideways_blocked = mtf_snap.htf_is_sideways or mtf_snap.ltf.is_sideways

        bias_long_ok = self.p.mtf_mode != "htf_er_bias" or mtf_snap.htf_trend_bias == 1
        bias_short_ok = self.p.mtf_mode != "htf_er_bias" or mtf_snap.htf_trend_bias == -1

        adx_exhausted = self.p.max_entry_adx > 0 and regime.adx > float(self.p.max_entry_adx)
        adx_too_low = self.p.entry_mode == "botrend_adx" and regime.adx < 20.0
        req_mtrend = self.p.require_mtrend and self.p.entry_mode not in ("botrend_adx", "botrend_mtf")
        allow_long = (
            (not sideways_blocked)
            and bias_long_ok
            and (not adx_exhausted)
            and (not adx_too_low)
            and (not req_mtrend or res.mtrend == 1)
            and (not self.p.require_waitit_zero or res.waitit == 0)
            and (not self.p.require_botrend_confluence or (res.mtrend == 1 and res.botrend == 1))
        )
        allow_short = (
            (not sideways_blocked)
            and bias_short_ok
            and (not adx_exhausted)
            and (not adx_too_low)
            and (not req_mtrend or res.mtrend == -1)
            and (not self.p.require_waitit_zero or res.waitit == 0)
            and (not self.p.require_botrend_confluence or (res.mtrend == -1 and res.botrend == -1))
        )

        # Exit filters evaluated before/alongside entries
        exit_waitit = self.p.exit_on_waitit or self.p.entry_mode in ("botrend_adx", "botrend_mtf", "mtrend_pullback")
        if self.position.size != 0 and exit_waitit and res.waitit > 0:
            self._last_exit_reason = "waitit"
            self.close()
            return
        if self.p.entry_mode == "mtrend_pullback":
            if (self.position.size > 0 and res.mtrend != 1) or (self.position.size < 0 and res.mtrend != -1):
                self._last_exit_reason = "mtrend_flip"
                self.close()
                return
        if self.p.exit_on_botrend_flip or self.p.entry_mode in ("botrend_adx", "botrend_mtf"):
            if self.position.size > 0 and res.botrend == -1:
                self._last_exit_reason = "botrend_flip"
                self.close()
                if allow_short and sell_sig:
                    order_size = self._compute_order_size(res)
                    if order_size > 0:
                        self._active_regime = "trend"
                        self.sell(size=order_size)
                return
            if self.position.size < 0 and res.botrend == 1:
                self._last_exit_reason = "botrend_flip"
                self.close()
                if allow_long and buy_sig:
                    order_size = self._compute_order_size(res)
                    if order_size > 0:
                        self._active_regime = "trend"
                        self.buy(size=order_size)
                return

        if buy_sig:
            if self.position.size < 0:
                self.close()
            if self.position.size <= 0 and allow_long:
                order_size = self._compute_order_size(res)
                if order_size > 0:
                    self._active_regime = "trend"
                    self.buy(size=order_size)
        elif sell_sig:
            if self.position.size > 0:
                self.close()
            if self.position.size >= 0 and allow_short:
                order_size = self._compute_order_size(res)
                if order_size > 0:
                    self._active_regime = "trend"
                    self.sell(size=order_size)
        elif self.position.size == 0 and self.p.sideways_mode == "strategy_a" and regime.is_sideways:
            equity = max(float(self.broker.getvalue()), 0.0)
            risk_amt = equity * (float(self.p.sideways_risk_pct) / 100.0)
            max_aff = (equity * 0.95) / max(res.close, 1e-6)
            if regime.sweep_buy:
                sl = res.low - 0.2 * regime.atr14
                tp = regime.range_mid if regime.range_mid > res.close else regime.range_high
                stop_dist = max(res.close - sl, 1e-6)
                sz = round(min(risk_amt / stop_dist, max_aff), 6)
                if sz > 0 and tp > res.close:
                    self._active_regime = "sideways"
                    self._sw_sl = sl
                    self._sw_tp = tp
                    self.buy(size=sz)
            elif regime.sweep_sell:
                sl = res.high + 0.2 * regime.atr14
                tp = regime.range_mid if regime.range_mid < res.close else regime.range_low
                stop_dist = max(sl - res.close, 1e-6)
                sz = round(min(risk_amt / stop_dist, max_aff), 6)
                if sz > 0 and tp < res.close:
                    self._active_regime = "sideways"
                    self._sw_sl = sl
                    self._sw_tp = tp
                    self.sell(size=sz)
        elif self.position.size > 0 and (self.p.stop_mode != "none" or self.p.hard_stop_boxes > 0):
            hard_hit = (
                self.p.hard_stop_boxes > 0
                and self._entry_price > 0
                and self._entry_box > 0
                and res.close <= (self._entry_price - float(self.p.hard_stop_boxes) * self._entry_box)
            )
            stop_hit = hard_hit or (
                (self.p.stop_mode == "tsl" and res.tsl > 0 and res.close < res.tsl)
                or (self.p.stop_mode == "oprice" and res.oprice > 0 and res.close < res.oprice)
                or (self.p.stop_mode == "boline" and res.boline is not None and res.close < res.boline)
            )
            if stop_hit:
                self.close()
                return
        elif self.position.size < 0 and (self.p.stop_mode != "none" or self.p.hard_stop_boxes > 0):
            hard_hit = (
                self.p.hard_stop_boxes > 0
                and self._entry_price > 0
                and self._entry_box > 0
                and res.close >= (self._entry_price + float(self.p.hard_stop_boxes) * self._entry_box)
            )
            stop_hit = hard_hit or (
                (self.p.stop_mode == "tsl" and res.tsl > 0 and res.close > res.tsl)
                or (self.p.stop_mode == "oprice" and res.oprice > 0 and res.close > res.oprice)
                or (self.p.stop_mode == "boline" and res.boline is not None and res.close > res.boline)
            )
            if stop_hit:
                self.close()
                return

        # Track favorable excursion and apply breakeven / partial TP / trailing stop
        if self.position.size > 0 and self._entry_price > 0:
            self._best_price = max(self._best_price, res.high)
            if (
                self.p.be_trigger_boxes > 0
                and self._entry_box > 0
                and (self._best_price - self._entry_price) >= float(self.p.be_trigger_boxes) * self._entry_box
                and res.close <= (self._entry_price + float(self.p.be_offset_boxes) * self._entry_box)
            ):
                self.close()
                return
            if (
                not self._partial_taken
                and self.p.partial_tp_boxes > 0
                and (res.close - self._entry_price) >= self.p.partial_tp_boxes * res.box
            ):
                tp_size = round(abs(self.position.size) * float(self.p.partial_tp_frac), 6)
                if tp_size > 0:
                    self.sell(size=tp_size)
                    self._partial_taken = True
            elif self._partial_taken and self.p.trail_after_tp:
                if res.close <= self._entry_price or res.close <= (self._best_price - 2.0 * res.box):
                    self.close()
        elif self.position.size < 0 and self._entry_price > 0:
            self._best_price = min(self._best_price, res.low) if self._best_price > 0 else res.low
            if (
                self.p.be_trigger_boxes > 0
                and self._entry_box > 0
                and (self._entry_price - self._best_price) >= float(self.p.be_trigger_boxes) * self._entry_box
                and res.close >= (self._entry_price - float(self.p.be_offset_boxes) * self._entry_box)
            ):
                self.close()
                return
            if (
                not self._partial_taken
                and self.p.partial_tp_boxes > 0
                and (self._entry_price - res.close) >= self.p.partial_tp_boxes * res.box
            ):
                tp_size = round(abs(self.position.size) * float(self.p.partial_tp_frac), 6)
                if tp_size > 0:
                    self.buy(size=tp_size)
                    self._partial_taken = True
            elif self._partial_taken and self.p.trail_after_tp:
                if res.close >= self._entry_price or res.close >= (self._best_price + 2.0 * res.box):
                    self.close()

    def notify_trade(self, trade: bt.Trade) -> None:
        dt = pd.Timestamp(self.data.datetime.datetime(0), tz="UTC")
        if trade.justopened:
            self._trade_seq += 1
            self._entry_price = float(trade.price)
            self._entry_box = float(self.results[-1].box) if self.results else 0.0
            self._partial_taken = False
            self._best_price = float(trade.price)
            side = "buy" if trade.size > 0 else "sell"
            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"Open {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": float(trade.price),
                    "pnl": None,
                }
            )
        elif trade.isclosed:
            self._entry_price = 0.0
            self._partial_taken = False
            self._best_price = 0.0
            self._active_regime = "trend"
            side = "buy" if self.trades_log and self.trades_log[-1]["side"] == "buy" else "sell"
            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"close {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": float(self.data.close[0]),
                    "pnl": float(trade.pnlcomm),
                    "exit_reason": self._last_exit_reason,
                }
            )


def run_backtest(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    algo_name: str = "renko_mtrend",
    timeframe_minutes: int = 15,
    max_ticks: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cash: float = 10_000.0,
    commission: float = 0.0005,
    risk_pct: float = 1.0,
    modevalue: int = 14,
    breakout_length: int = 2,
    require_mtrend: bool = True,
    require_waitit_zero: bool = True,
    stop_mode: str = "tsl",
    output_html: str | Path = DEFAULT_REPORT_PATH,
) -> dict:
    """Run the full tick-to-OHLC -> Backtrader -> HTML report pipeline."""
    df = stream_ticks_to_ohlc(csv_path, timeframe_minutes=timeframe_minutes, max_ticks=max_ticks)
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df[df.index < pd.Timestamp(end_date, tz="UTC")]

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    cerebro.broker.setcommission(commission=commission)
    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)
    cerebro.addstrategy(
        RenkoMtrendStrategy,
        algo_name=algo_name,
        risk_pct=risk_pct,
        modevalue=modevalue,
        breakout_length=breakout_length,
        require_mtrend=require_mtrend,
        require_waitit_zero=require_waitit_zero,
        stop_mode=stop_mode,
    )
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")

    strats = cerebro.run()
    strat: RenkoMtrendStrategy = strats[0]
    html_path = generate_html_report(strat.results, strat.trades_log, strat.equity_curve, output_html)

    ta = strat.analyzers.trades.get_analysis()
    dd = strat.analyzers.dd.get_analysis()
    total_closed = ta.get("total", {}).get("closed", 0)
    won = ta.get("won", {}).get("total", 0)
    return {
        "algo": algo_name,
        "bars": len(df),
        "final_value": float(cerebro.broker.getvalue()),
        "total_closed_trades": total_closed,
        "won_trades": won,
        "max_drawdown_pct": float(dd.get("max", {}).get("drawdown", 0.0)),
        "html_path": str(html_path),
    }


def main() -> None:
    """CLI entrypoint for running backtests."""
    parser = argparse.ArgumentParser(description="Run causal algo Backtrader simulation.")
    parser.add_argument("--algo", default="renko_mtrend", choices=list_algos(), help="Algorithm name")
    parser.add_argument("--csv", default=str(DEFAULT_DATA_PATH), help="Path to raw tick CSV")
    parser.add_argument("--tf", type=int, default=15, help="Bar timeframe in minutes")
    parser.add_argument("--max-ticks", type=int, default=None, help="Max ticks to stream")
    parser.add_argument("--start-date", default=None, help="Filter start date (UTC), e.g. 2026-12-01")
    parser.add_argument("--end-date", default=None, help="Filter end date (UTC), e.g. 2026-12-02")
    parser.add_argument("--cash", type=float, default=10_000.0, help="Starting cash")
    parser.add_argument("--risk-pct", type=float, default=1.0, help="Risk %% per trade")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="Output HTML report path")
    args = parser.parse_args()

    summary = run_backtest(
        csv_path=args.csv,
        algo_name=args.algo,
        timeframe_minutes=args.tf,
        max_ticks=args.max_ticks,
        start_date=args.start_date,
        end_date=args.end_date,
        cash=args.cash,
        risk_pct=args.risk_pct,
        output_html=args.out,
    )
    print(summary)


if __name__ == "__main__":
    main()
