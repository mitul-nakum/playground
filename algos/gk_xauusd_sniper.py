"""Causal bar-by-bar implementation of GK XAUUSD Sniper Adaptive (Pine v6)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class GKSniperBarResult:
    """Snapshot of GK XAUUSD Sniper Adaptive state on a closed bar."""

    dt: pd.Timestamp
    bar_index: int
    open: float
    high: float
    low: float
    close: float
    main_line: float
    fast_line: float
    ema_bias: float
    atr: float
    bull_trend: bool
    bear_trend: bool
    buy_score: int
    sell_score: int
    final_buy: bool
    final_sell: bool
    buy_tp: bool
    sell_tp: bool
    trend_dir: int
    trade_dir: int
    entry_price: Optional[float]


class GKXauusdSniperState:
    """Strictly causal O(1) per-bar state machine matching GK XAUUSD Sniper Adaptive."""

    def __init__(
        self,
        main_len: int = 25,
        fast_len: int = 9,
        ema_bias_len: int = 200,
        atr_len: int = 14,
        structure_lookback: int = 5,
        slope_lookback: int = 2,
        pullback_window: int = 2,
        min_body_atr: float = 0.18,
        min_slope_atr: float = 0.08,
        min_sep_atr: float = 0.08,
        max_stretch_atr: float = 1.25,
        chop_thresh_atr: float = 0.16,
        score_to_print: int = 3,
        tp_move: float = 11.0,
    ) -> None:
        self.main_len = main_len
        self.fast_len = fast_len
        self.ema_bias_len = ema_bias_len
        self.atr_len = atr_len
        self.structure_lookback = structure_lookback
        self.slope_lookback = slope_lookback
        self.pullback_window = pullback_window
        self.min_body_atr = min_body_atr
        self.min_slope_atr = min_slope_atr
        self.min_sep_atr = min_sep_atr
        self.max_stretch_atr = max_stretch_atr
        self.chop_thresh_atr = chop_thresh_atr
        self.score_to_print = score_to_print
        self.tp_move = tp_move

        self.lag_main = int(math.floor((main_len - 1) / 2))
        self.lag_fast = int(math.floor((fast_len - 1) / 2))

        self._alpha_main = 2.0 / (main_len + 1.0)
        self._alpha_fast = 2.0 / (fast_len + 1.0)
        self._alpha_bias = 2.0 / (ema_bias_len + 1.0)
        self._alpha_atr = 1.0 / atr_len

        self.bar_index = -1
        self._closes: deque[float] = deque(maxlen=max(self.lag_main, self.lag_fast, 2) + 1)
        self._highs_struct: deque[float] = deque(maxlen=structure_lookback + 1)
        self._lows_struct: deque[float] = deque(maxlen=structure_lookback + 1)
        self._highs_chop: deque[float] = deque(maxlen=5)
        self._lows_chop: deque[float] = deque(maxlen=5)
        self._main_lines: deque[float] = deque(maxlen=slope_lookback + 1)

        self._main_line: Optional[float] = None
        self._fast_line: Optional[float] = None
        self._prev_fast_line: Optional[float] = None
        self._prev_main_line: Optional[float] = None
        self._ema_bias: Optional[float] = None
        self._atr: Optional[float] = None
        self._atr_warmup: list[float] = []

        self._prev_high: Optional[float] = None
        self._prev_low: Optional[float] = None
        self._prev_close: Optional[float] = None

        self._bars_since_bull_touch: Optional[int] = None
        self._bars_since_bear_touch: Optional[int] = None

        # 1 print per trend state
        self.trend_dir: int = 0
        self.trend_printed: bool = False

        # TP engine state
        self.entry_price: Optional[float] = None
        self.entry_bar: Optional[int] = None
        self.trade_dir: int = 0
        self.tp_done: bool = False

    @staticmethod
    def _ema_step(prev: Optional[float], val: float, alpha: float) -> float:
        if prev is None:
            return val
        return alpha * val + (1.0 - alpha) * prev

    def update(
        self,
        dt: pd.Timestamp,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float = 1.0,
    ) -> GKSniperBarResult:
        """Process one closed OHLC bar causally."""
        self.bar_index += 1
        self._closes.append(close)
        self._highs_chop.append(high)
        self._lows_chop.append(low)

        # ATR (Wilder RMA of True Range)
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

        if self._atr is None:
            self._atr_warmup.append(tr)
            if len(self._atr_warmup) == self.atr_len:
                self._atr = sum(self._atr_warmup) / self.atr_len
            else:
                self._atr = sum(self._atr_warmup) / len(self._atr_warmup)
        else:
            self._atr = self._alpha_atr * tr + (1.0 - self._alpha_atr) * self._atr
        atr = self._atr

        # ZLEMA mainLine
        if self.lag_main > 0 and len(self._closes) > self.lag_main:
            main_adj = close + (close - self._closes[-1 - self.lag_main])
        else:
            main_adj = close
        self._prev_main_line = self._main_line
        self._main_line = self._ema_step(self._main_line, main_adj, self._alpha_main)
        main_line = self._main_line
        self._main_lines.append(main_line)

        # ZLEMA fastLine
        if self.lag_fast > 0 and len(self._closes) > self.lag_fast:
            fast_adj = close + (close - self._closes[-1 - self.lag_fast])
        else:
            fast_adj = close
        self._prev_fast_line = self._fast_line
        self._fast_line = self._ema_step(self._fast_line, fast_adj, self._alpha_fast)
        fast_line = self._fast_line

        # EMA Bias
        self._ema_bias = self._ema_step(self._ema_bias, close, self._alpha_bias)
        ema_bias = self._ema_bias

        # Slopes & Separation
        if len(self._main_lines) > self.slope_lookback:
            main_slope = main_line - self._main_lines[-1 - self.slope_lookback]
        else:
            main_slope = 0.0
        fast_slope = (fast_line - self._prev_fast_line) if self._prev_fast_line is not None else 0.0
        sep = abs(fast_line - main_line)

        bull_slope_ok = main_slope > atr * self.min_slope_atr
        bear_slope_ok = main_slope < -atr * self.min_slope_atr

        bull_sep_ok = fast_line > main_line and sep > atr * self.min_sep_atr
        bear_sep_ok = fast_line < main_line and sep > atr * self.min_sep_atr

        bull_bias = close > ema_bias
        bear_bias = close < ema_bias

        bull_trend = close > main_line and fast_line > main_line and bull_slope_ok
        bear_trend = close < main_line and fast_line < main_line and bear_slope_ok

        # Candle quality
        body_size = abs(close - open_p)
        body_strong = body_size > atr * self.min_body_atr
        range_bar = high - low

        bull_candle = close > open_p and close >= high - range_bar * 0.35
        bear_candle = close < open_p and close <= low + range_bar * 0.35

        bull_expansion = (
            self._prev_high is not None and close > self._prev_high and bull_candle and body_strong
        )
        bear_expansion = (
            self._prev_low is not None and close < self._prev_low and bear_candle and body_strong
        )

        # Structure (prevHigh / prevLow over prior structureLookback bars)
        if len(self._highs_struct) > 0:
            struct_high = max(self._highs_struct)
            struct_low = min(self._lows_struct)
            bull_break = close > struct_high or high > struct_high
            bear_break = close < struct_low or low < struct_low
        else:
            bull_break = False
            bear_break = False

        self._highs_struct.append(high)
        if len(self._highs_struct) > self.structure_lookback:
            self._highs_struct.popleft()
        self._lows_struct.append(low)
        if len(self._lows_struct) > self.structure_lookback:
            self._lows_struct.popleft()

        # Pullback
        bull_pullback_touch = low <= fast_line or low <= main_line or close <= fast_line
        bear_pullback_touch = high >= fast_line or high >= main_line or close >= fast_line

        if bull_pullback_touch:
            self._bars_since_bull_touch = 0
        elif self._bars_since_bull_touch is not None:
            self._bars_since_bull_touch += 1

        if bear_pullback_touch:
            self._bars_since_bear_touch = 0
        elif self._bars_since_bear_touch is not None:
            self._bars_since_bear_touch += 1

        recent_bull_touch = (
            self._bars_since_bull_touch is not None
            and 0 <= self._bars_since_bull_touch <= self.pullback_window
        )
        recent_bear_touch = (
            self._bars_since_bear_touch is not None
            and 0 <= self._bars_since_bear_touch <= self.pullback_window
        )

        prev_c = self._prev_close
        prev_f = self._prev_fast_line
        prev_m = self._prev_main_line
        bull_reclaim = (
            (prev_c is not None and prev_f is not None and close > fast_line and prev_c <= prev_f)
            or (prev_f is not None and prev_m is not None and fast_line > main_line and prev_f <= prev_m)
        )
        bear_reject = (
            (prev_c is not None and prev_f is not None and close < fast_line and prev_c >= prev_f)
            or (prev_f is not None and prev_m is not None and fast_line < main_line and prev_f >= prev_m)
        )

        # Anti-chop & Stretch & Momentum
        range_now = max(self._highs_chop) - min(self._lows_chop)
        not_choppy = range_now > atr * self.chop_thresh_atr

        bull_stretch = abs(close - main_line) <= atr * self.max_stretch_atr
        bear_stretch = abs(close - main_line) <= atr * self.max_stretch_atr

        bull_momentum = prev_c is not None and fast_slope > 0 and close > prev_c
        bear_momentum = prev_c is not None and fast_slope < 0 and close < prev_c

        # Scoring
        buy_score = (
            int(bull_trend)
            + int(bull_sep_ok)
            + int(bull_bias)
            + int(bull_expansion)
            + int(bull_break)
            + int(recent_bull_touch and bull_reclaim)
            + int(not_choppy)
            + int(bull_stretch)
            + int(bull_momentum)
        )
        sell_score = (
            int(bear_trend)
            + int(bear_sep_ok)
            + int(bear_bias)
            + int(bear_expansion)
            + int(bear_break)
            + int(recent_bear_touch and bear_reject)
            + int(not_choppy)
            + int(bear_stretch)
            + int(bear_momentum)
        )

        # Entry engine
        impulse_buy = (
            bull_trend and bull_sep_ok and bull_expansion and bull_bias and bull_momentum and not_choppy
        )
        impulse_sell = (
            bear_trend and bear_sep_ok and bear_expansion and bear_bias and bear_momentum and not_choppy
        )
        pullback_buy = (
            bull_trend
            and recent_bull_touch
            and bull_reclaim
            and bull_candle
            and body_strong
            and bull_stretch
            and bull_momentum
            and not_choppy
        )
        pullback_sell = (
            bear_trend
            and recent_bear_touch
            and bear_reject
            and bear_candle
            and body_strong
            and bear_stretch
            and bear_momentum
            and not_choppy
        )

        raw_buy = impulse_buy or pullback_buy or buy_score >= self.score_to_print
        raw_sell = impulse_sell or pullback_sell or sell_score >= self.score_to_print

        # 1 print per trend (barstate.isconfirmed == True on closed bar)
        bull_flip = bull_trend and bull_momentum
        bear_flip = bear_trend and bear_momentum

        if self.trend_dir == 0 and bull_trend:
            self.trend_dir = 1
        if self.trend_dir == 0 and bear_trend:
            self.trend_dir = -1

        new_bull_trend = bull_flip and self.trend_dir != 1
        new_bear_trend = bear_flip and self.trend_dir != -1

        if new_bull_trend:
            self.trend_dir = 1
        elif new_bear_trend:
            self.trend_dir = -1

        if new_bull_trend or new_bear_trend:
            self.trend_printed = False

        buy_allowed = (self.trend_dir == 1 or bull_trend) and not self.trend_printed
        sell_allowed = (self.trend_dir == -1 or bear_trend) and not self.trend_printed

        gk_buy = raw_buy and buy_allowed
        gk_sell = raw_sell and sell_allowed

        if gk_buy or gk_sell:
            self.trend_printed = True

        final_buy = close > main_line and bull_candle and gk_buy
        final_sell = close < main_line and bear_candle and gk_sell

        # TP Engine
        if final_buy:
            self.entry_price = close
            self.entry_bar = self.bar_index
            self.trade_dir = 1
            self.tp_done = False
        elif final_sell:
            self.entry_price = close
            self.entry_bar = self.bar_index
            self.trade_dir = -1
            self.tp_done = False

        after_entry = self.entry_bar is not None and self.bar_index > self.entry_bar
        buy_tp = (
            after_entry
            and self.trade_dir == 1
            and not self.tp_done
            and self.entry_price is not None
            and high >= self.entry_price + self.tp_move
        )
        sell_tp = (
            after_entry
            and self.trade_dir == -1
            and not self.tp_done
            and self.entry_price is not None
            and low <= self.entry_price - self.tp_move
        )
        if buy_tp or sell_tp:
            self.tp_done = True

        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        return GKSniperBarResult(
            dt=dt,
            bar_index=self.bar_index,
            open=open_p,
            high=high,
            low=low,
            close=close,
            main_line=main_line,
            fast_line=fast_line,
            ema_bias=ema_bias,
            atr=atr,
            bull_trend=bull_trend,
            bear_trend=bear_trend,
            buy_score=buy_score,
            sell_score=sell_score,
            final_buy=final_buy,
            final_sell=final_sell,
            buy_tp=buy_tp,
            sell_tp=sell_tp,
            trend_dir=self.trend_dir,
            trade_dir=self.trade_dir,
            entry_price=self.entry_price,
        )
