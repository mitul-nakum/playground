"""Backtrader Strategy wrapper and pure raw Renko simulation runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import backtrader as bt
import pandas as pd

from algos import get_algo, list_algos
from backtest.data import DEFAULT_DATA_PATH, stream_ticks_to_ohlc
from backtest.report import DEFAULT_REPORT_PATH, generate_html_report


class FixedUnitCommission(bt.CommInfoBase):
    """Fixed dollar commission per unit traded (e.g. $30/BTC or $0.35/oz per side)."""

    params = (
        ("commission", 0.0),
        ("stocklike", True),
        ("commtype", bt.CommInfoBase.COMM_FIXED),
    )

    def _getcommission(self, size: float, price: float, pseudoexec: bool) -> float:
        return abs(float(size)) * float(self.p.commission)


class RenkoMtrendStrategy(bt.Strategy):
    """Pure raw Renko chart strategy executing on RenkoMtrendState signals."""

    params = dict(
        algo_name="renko_mtrend",
        mode="ATR",
        modevalue=14,
        boxsize=10.0,
        source="hl",
        breakout_length=1,
        min_box_pct=0.0,
        tremalen=34,
        barcountwhip=3,
        thsreversal=3.0,
        thsreversal2=1.5,
        signal_mode="botrend",
        use_mtrend_gate=False,
        exit_on_waitit=False,
        risk_pct=1.0,
        size=0.1,
        entry_gate=None,
        exit_gate=None,
        htf_exit_only=False,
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
        self.results: list[Any] = []
        self.trades_log: list[dict] = []
        self.closed_trades: list[dict] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []
        self._last_exit_reason: str = "other"
        self._last_exec_price: Optional[float] = None
        self._trade_seq: int = 0
        self._active_trade: Optional[dict] = None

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
        self.results.append(res)
        self.equity_curve.append((dt, float(self.broker.getvalue())))

        pos = self.position.size

        # Optional exit on waitit
        if self.p.exit_on_waitit and pos != 0 and res.waitit != 0:
            self._last_exit_reason = "waitit"
            self.close()
            return

        # Optional external exit_gate (closes without flipping)
        if self.p.exit_gate is not None and pos != 0:
            if callable(self.p.exit_gate):
                should_exit = bool(self.p.exit_gate(dt, pos))
            else:
                eg_val = self.p.exit_gate.get(dt, 0)
                if self.p.htf_exit_only:
                    should_exit = (pos > 0 and eg_val <= 0) or (pos < 0 and eg_val >= 0)
                else:
                    should_exit = (pos > 0 and eg_val == -1) or (pos < 0 and eg_val == 1)
            if should_exit:
                self._last_exit_reason = "exit_gate"
                self.close()
                return

        if self.p.htf_exit_only and pos != 0:
            return

        if self.p.signal_mode == "botrend":
            long_sig = res.set_a == 1
            short_sig = res.set_b == 1
            exit_long = res.botrend == -1
            exit_short = res.botrend == 1
        else:
            long_sig = res.bo_long
            short_sig = res.bo_short
            exit_long = res.bo_short or res.botrend == -1
            exit_short = res.bo_long or res.botrend == 1

        if self.p.use_mtrend_gate:
            long_sig = long_sig and (res.mtrend == 1)
            short_sig = short_sig and (res.mtrend == -1)

        allow_long = True
        allow_short = True
        if self.p.entry_gate is not None:
            eg_val = self.p.entry_gate.get(dt, False)
            if isinstance(eg_val, (bool,)):
                allow_long = allow_short = eg_val
            elif hasattr(eg_val, "item") and isinstance(eg_val.item(), bool):
                allow_long = allow_short = bool(eg_val)
            else:
                iv = int(eg_val)
                allow_long = iv == 1
                allow_short = iv == -1

        if pos > 0 and exit_long:
            if short_sig and allow_short:
                size = self._compute_order_size(res)
                if size > 0:
                    self._last_exit_reason = "flip"
                    self.close()
                    self.sell(size=size)
                    return
            self._last_exit_reason = "botrend_flip"
            self.close()
            return

        if pos < 0 and exit_short:
            if long_sig and allow_long:
                size = self._compute_order_size(res)
                if size > 0:
                    self._last_exit_reason = "flip"
                    self.close()
                    self.buy(size=size)
                    return
            self._last_exit_reason = "botrend_flip"
            self.close()
            return

        if pos == 0:
            if long_sig and allow_long:
                size = self._compute_order_size(res)
                if size > 0:
                    self.buy(size=size)
            elif short_sig and allow_short:
                size = self._compute_order_size(res)
                if size > 0:
                    self.sell(size=size)

    def notify_order(self, order: bt.Order) -> None:
        if order.status == order.Completed:
            self._last_exec_price = float(order.executed.price)

    def notify_trade(self, trade: bt.Trade) -> None:
        dt = pd.Timestamp(self.data.datetime.datetime(0), tz="UTC")
        if trade.justopened:
            self._trade_seq += 1
            side = "buy" if trade.size > 0 else "sell"
            direction = "LONG" if trade.size > 0 else "SHORT"
            entry_price = float(trade.price)
            self._active_trade = {
                "id": self._trade_seq,
                "direction": direction,
                "entry_dt": dt,
                "entry_price": entry_price,
            }
            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"Open {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": entry_price,
                    "pnl": None,
                }
            )
        elif trade.isclosed:
            exit_price = (
                self._last_exec_price
                if self._last_exec_price is not None
                else float(self.data.close[0])
            )
            self._last_exec_price = None
            side = (
                "buy"
                if self.trades_log and self.trades_log[-1]["side"] == "buy"
                else "sell"
            )
            pnl = float(trade.pnlcomm)
            exit_reason = self._last_exit_reason
            self._last_exit_reason = "other"

            if self._active_trade is not None:
                self._active_trade.update(
                    {
                        "exit_dt": dt,
                        "exit_price": exit_price,
                        "pnl": pnl,
                        "exit_reason": exit_reason,
                    }
                )
                self.closed_trades.append(self._active_trade)
                self._active_trade = None

            self.trades_log.append(
                {
                    "id": self._trade_seq,
                    "action": f"close {side} #{self._trade_seq}",
                    "side": side,
                    "dt": dt,
                    "price": exit_price,
                    "pnl": pnl,
                    "exit_reason": exit_reason,
                }
            )


def run_backtest(
    data_or_path: pd.DataFrame | str | Path = DEFAULT_DATA_PATH,
    algo_name: str = "renko_mtrend",
    timeframe_minutes: int = 30,
    max_ticks: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    cash: float = 100_000.0,
    commission: float = 0.0,
    commission_per_unit: Optional[float] = None,
    strategy_kwargs: Optional[dict[str, Any]] = None,
    output_html: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run the tick-to-OHLC -> Backtrader pure raw Renko simulation."""
    if isinstance(data_or_path, pd.DataFrame):
        df = data_or_path
    else:
        df = stream_ticks_to_ohlc(
            data_or_path, timeframe_minutes=timeframe_minutes, max_ticks=max_ticks
        )

    if start_date:
        df = df[df.index >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df[df.index < pd.Timestamp(end_date, tz="UTC")]

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(cash)
    if commission_per_unit is not None:
        cerebro.broker.addcommissioninfo(
            FixedUnitCommission(commission=commission_per_unit)
        )
    else:
        cerebro.broker.setcommission(commission=commission)

    data = bt.feeds.PandasData(dataname=df)
    cerebro.adddata(data)

    kwargs = dict(strategy_kwargs or {})
    kwargs.setdefault("algo_name", algo_name)
    cerebro.addstrategy(RenkoMtrendStrategy, **kwargs)
    cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
    cerebro.addanalyzer(bt.analyzers.DrawDown, _name="dd")

    strats = cerebro.run()
    strat: RenkoMtrendStrategy = strats[0]

    html_path = None
    if output_html is not None:
        html_path = str(
            generate_html_report(
                strat.results, strat.trades_log, strat.equity_curve, output_html
            )
        )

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
        "trades": strat.closed_trades,
        "equity_curve": strat.equity_curve,
        "html_path": html_path,
    }


def main() -> None:
    """CLI entrypoint for running pure raw Renko backtests."""
    parser = argparse.ArgumentParser(description="Run pure raw Renko Backtrader simulation.")
    parser.add_argument("--algo", default="renko_mtrend", choices=list_algos(), help="Algorithm name")
    parser.add_argument("--csv", default=str(DEFAULT_DATA_PATH), help="Path to raw tick CSV")
    parser.add_argument("--tf", type=int, default=30, help="Bar timeframe in minutes")
    parser.add_argument("--max-ticks", type=int, default=None, help="Max ticks to stream")
    parser.add_argument("--start-date", default=None, help="Filter start date (UTC)")
    parser.add_argument("--end-date", default=None, help="Filter end date (UTC)")
    parser.add_argument("--cash", type=float, default=100_000.0, help="Starting cash")
    parser.add_argument("--risk-pct", type=float, default=1.0, help="Risk %% per trade")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_PATH), help="Output HTML report path")
    args = parser.parse_args()

    summary = run_backtest(
        data_or_path=args.csv,
        algo_name=args.algo,
        timeframe_minutes=args.tf,
        max_ticks=args.max_ticks,
        start_date=args.start_date,
        end_date=args.end_date,
        cash=args.cash,
        strategy_kwargs={"risk_pct": args.risk_pct},
        output_html=args.out,
    )
    print(
        {
            "algo": summary["algo"],
            "bars": summary["bars"],
            "final_value": summary["final_value"],
            "total_closed_trades": summary["total_closed_trades"],
            "won_trades": summary["won_trades"],
            "max_drawdown_pct": summary["max_drawdown_pct"],
            "html_path": summary["html_path"],
        }
    )


if __name__ == "__main__":
    main()
