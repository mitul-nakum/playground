"""Fast ADX-free regime detector (Kaufman ER) and strictly causal HTF bar aggregator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class FastRegimeSnapshot:
    er: float
    atr_fast: float
    atr_slow: float
    atr_ratio: float
    ema21: float
    ema21_slope_norm: float
    is_sideways: bool
    breakout_override: bool
    trend_bias: int  # +1 if close > ema21 else -1


class FastSidewaysDetector:
    """ADX-free regime detector using Kaufman Efficiency Ratio, fast/slow ATR ratio, and EMA21."""

    def __init__(
        self,
        er_period: int = 10,
        er_threshold: float = 0.28,
        breakout_er: float = 0.45,
        atr_fast: int = 7,
        atr_slow: int = 48,
        ema_period: int = 21,
    ) -> None:
        self.er_period = er_period
        self.er_threshold = er_threshold
        self.breakout_er = breakout_er
        self.atr_fast_period = atr_fast
        self.atr_slow_period = atr_slow
        self.ema_period = ema_period

        self._closes: deque[float] = deque(maxlen=er_period + 1)
        self._prev_close: Optional[float] = None
        self._atr_fast_val: Optional[float] = None
        self._atr_slow_val: Optional[float] = None
        self._ema21: Optional[float] = None
        self._prev_ema21: Optional[float] = None

    def update(self, open_: float, high: float, low: float, close: float, volume: float = 0.0) -> FastRegimeSnapshot:
        _ = open_, volume
        self._closes.append(close)

        # True Range & Wilder/EMA ATRs
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close

        af_fast = 1.0 / max(self.atr_fast_period, 1)
        af_slow = 1.0 / max(self.atr_slow_period, 1)
        self._atr_fast_val = tr if self._atr_fast_val is None else (1.0 - af_fast) * self._atr_fast_val + af_fast * tr
        self._atr_slow_val = tr if self._atr_slow_val is None else (1.0 - af_slow) * self._atr_slow_val + af_slow * tr
        atr_ratio = self._atr_fast_val / max(self._atr_slow_val, 1e-9)

        # EMA21 & normalized slope
        alpha_ema = 2.0 / (self.ema_period + 1.0)
        self._prev_ema21 = self._ema21
        self._ema21 = close if self._ema21 is None else alpha_ema * close + (1.0 - alpha_ema) * self._ema21
        ema_slope = 0.0 if self._prev_ema21 is None else (self._ema21 - self._prev_ema21) / max(self._atr_fast_val, 1e-9)

        # Kaufman Efficiency Ratio over er_period
        er = 0.0
        if len(self._closes) == self.er_period + 1:
            net_change = abs(self._closes[-1] - self._closes[0])
            volatility = sum(abs(self._closes[i] - self._closes[i - 1]) for i in range(1, len(self._closes)))
            er = 0.0 if volatility == 0.0 else net_change / volatility

        breakout_override = er >= self.breakout_er
        is_sideways = (er < self.er_threshold) and (not breakout_override)
        trend_bias = 1 if close > self._ema21 else -1

        return FastRegimeSnapshot(
            er=er,
            atr_fast=self._atr_fast_val,
            atr_slow=self._atr_slow_val,
            atr_ratio=atr_ratio,
            ema21=self._ema21,
            ema21_slope_norm=ema_slope,
            is_sideways=is_sideways,
            breakout_override=breakout_override,
            trend_bias=trend_bias,
        )


@dataclass(frozen=True)
class MTFSnapshot:
    ltf: FastRegimeSnapshot
    htf_er: float
    htf_is_sideways: bool
    htf_trend_bias: int
    htf_completed_bars: int


class CausalHTFAggregator:
    """Strictly causal 15m -> 1H (or configurable htf_minutes) bar aggregator."""

    def __init__(
        self,
        htf_minutes: int = 60,
        er_period: int = 10,
        er_threshold: float = 0.28,
        breakout_er: float = 0.45,
        ema_period: int = 50,
    ) -> None:
        self.htf_minutes = htf_minutes
        self.ltf_detector = FastSidewaysDetector(
            er_period=er_period, er_threshold=er_threshold, breakout_er=breakout_er, ema_period=ema_period
        )
        self.htf_detector = FastSidewaysDetector(
            er_period=er_period, er_threshold=er_threshold, breakout_er=breakout_er, ema_period=ema_period
        )
        self._cur_bucket: Optional[pd.Timestamp] = None
        self._cur_o: float = 0.0
        self._cur_h: float = 0.0
        self._cur_l: float = 0.0
        self._cur_c: float = 0.0
        self._cur_v: float = 0.0

        self._htf_completed_bars: int = 0
        self._last_htf_snap = FastRegimeSnapshot(
            er=0.0,
            atr_fast=0.0,
            atr_slow=0.0,
            atr_ratio=1.0,
            ema21=0.0,
            ema21_slope_norm=0.0,
            is_sideways=True,
            breakout_override=False,
            trend_bias=1,
        )

    def _bucket_start(self, dt: pd.Timestamp) -> pd.Timestamp:
        return dt.floor(f"{self.htf_minutes}min")

    def update(
        self,
        dt: pd.Timestamp,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> MTFSnapshot:
        ltf_snap = self.ltf_detector.update(open_, high, low, close, volume)
        bucket = self._bucket_start(dt)

        if self._cur_bucket is None:
            self._cur_bucket = bucket
            self._cur_o, self._cur_h, self._cur_l, self._cur_c, self._cur_v = open_, high, low, close, volume
        elif bucket > self._cur_bucket:
            # Completed previous HTF bar -> update HTF detector causally
            self._last_htf_snap = self.htf_detector.update(
                self._cur_o, self._cur_h, self._cur_l, self._cur_c, self._cur_v
            )
            self._htf_completed_bars += 1
            self._cur_bucket = bucket
            self._cur_o, self._cur_h, self._cur_l, self._cur_c, self._cur_v = open_, high, low, close, volume
        else:
            self._cur_h = max(self._cur_h, high)
            self._cur_l = min(self._cur_l, low)
            self._cur_c = close
            self._cur_v += volume

        return MTFSnapshot(
            ltf=ltf_snap,
            htf_er=self._last_htf_snap.er,
            htf_is_sideways=self._last_htf_snap.is_sideways,
            htf_trend_bias=self._last_htf_snap.trend_bias,
            htf_completed_bars=self._htf_completed_bars,
        )
