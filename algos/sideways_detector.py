"""Strictly causal Live Sideways Regime Detector & Range Rejection signal generator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional


@dataclass
class RegimeSnapshot:
    """Bar-by-bar regime classification and Strategy A range-rejection signals."""

    adx: float
    adx_slope: float
    bb_width_pct: float
    atr14: float
    atr_ratio: float
    ema50_slope_norm: float
    vwap: float
    vwap_crossings: int
    range_high: float
    range_low: float
    range_mid: float
    live_range_score: int
    is_sideways: bool
    range_breakout_active: bool
    sweep_buy: bool
    sweep_sell: bool


class LiveSidewaysDetector:
    """Strictly causal 0-100 sideways regime detector + 12-bar range rejection."""

    def __init__(
        self,
        sideways_threshold: int = 65,
        range_lookback: int = 12,
        atr_period: int = 14,
        adx_period: int = 14,
        bb_period: int = 20,
        bb_pct_window: int = 100,
        atr_slow_window: int = 96,
        vwap_window: int = 96,
        breakout_adx: float = 22.0,
    ) -> None:
        self.sideways_threshold = sideways_threshold
        self.range_lookback = range_lookback
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.bb_period = bb_period
        self.bb_pct_window = bb_pct_window
        self.atr_slow_window = atr_slow_window
        self.vwap_window = vwap_window
        self.breakout_adx = breakout_adx

        self._bar_count = 0
        self._prev_high: Optional[float] = None
        self._prev_low: Optional[float] = None
        self._prev_close: Optional[float] = None

        # Wilder ATR / ADX state
        self._tr_init: list[float] = []
        self._pdm_init: list[float] = []
        self._ndm_init: list[float] = []
        self._atr14: Optional[float] = None
        self._smooth_pdm: Optional[float] = None
        self._smooth_ndm: Optional[float] = None
        self._dx_init: list[float] = []
        self._adx: Optional[float] = None
        self._prev_adx: Optional[float] = None

        self._atr_hist: Deque[float] = deque(maxlen=atr_slow_window)
        self._closes_bb: Deque[float] = deque(maxlen=bb_period)
        self._bb_widths: Deque[float] = deque(maxlen=bb_pct_window)

        self._ema50: Optional[float] = None
        self._ema50_hist: Deque[float] = deque(maxlen=6)

        self._pv_hist: Deque[float] = deque(maxlen=vwap_window)
        self._v_hist: Deque[float] = deque(maxlen=vwap_window)
        self._above_vwap_hist: Deque[int] = deque(maxlen=25)

        self._prior_highs: Deque[float] = deque(maxlen=range_lookback)
        self._prior_lows: Deque[float] = deque(maxlen=range_lookback)
        self._consec_outside = 0

    def update(
        self, open_p: float, high: float, low: float, close: float, volume: float
    ) -> RegimeSnapshot:
        """Advance regime state by one completed bar (strictly causal)."""
        self._bar_count += 1

        # Prior 12 completed bars define the current range before evaluating this bar
        if len(self._prior_highs) >= self.range_lookback:
            range_high = max(self._prior_highs)
            range_low = min(self._prior_lows)
        else:
            range_high = high
            range_low = low
        range_mid = 0.5 * (range_high + range_low)

        # True range & directional movement (Wilder)
        if self._prev_close is None:
            tr = high - low
            pdm = 0.0
            ndm = 0.0
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            up_move = high - self._prev_high  # type: ignore[operator]
            down_move = self._prev_low - low  # type: ignore[operator]
            pdm = up_move if (up_move > down_move and up_move > 0) else 0.0
            ndm = down_move if (down_move > up_move and down_move > 0) else 0.0

        n = self.atr_period
        if self._atr14 is None:
            self._tr_init.append(tr)
            self._pdm_init.append(pdm)
            self._ndm_init.append(ndm)
            if len(self._tr_init) == n:
                self._atr14 = sum(self._tr_init) / n
                self._smooth_pdm = sum(self._pdm_init) / n
                self._smooth_ndm = sum(self._ndm_init) / n
        else:
            self._atr14 = ((self._atr14 * (n - 1)) + tr) / n
            self._smooth_pdm = ((self._smooth_pdm * (n - 1)) + pdm) / n  # type: ignore[operator]
            self._smooth_ndm = ((self._smooth_ndm * (n - 1)) + ndm) / n  # type: ignore[operator]

        atr14 = self._atr14 if self._atr14 is not None else tr
        self._atr_hist.append(atr14)
        atr_slow = sum(self._atr_hist) / len(self._atr_hist)
        atr_ratio = (atr14 / atr_slow) if atr_slow > 0 else 1.0

        # ADX(14)
        if self._atr14 is not None and self._atr14 > 0:
            pdi = 100.0 * (self._smooth_pdm or 0.0) / self._atr14
            ndi = 100.0 * (self._smooth_ndm or 0.0) / self._atr14
            di_sum = pdi + ndi
            dx = (100.0 * abs(pdi - ndi) / di_sum) if di_sum > 0 else 0.0
            if self._adx is None:
                self._dx_init.append(dx)
                if len(self._dx_init) == self.adx_period:
                    self._adx = sum(self._dx_init) / self.adx_period
            else:
                self._prev_adx = self._adx
                self._adx = ((self._adx * (self.adx_period - 1)) + dx) / self.adx_period

        adx = self._adx if self._adx is not None else 25.0
        adx_slope = (adx - self._prev_adx) if self._prev_adx is not None else 0.0

        # Bollinger Band Width & 100-bar percentile
        self._closes_bb.append(close)
        if len(self._closes_bb) >= self.bb_period:
            mean_bb = sum(self._closes_bb) / len(self._closes_bb)
            var_bb = sum((c - mean_bb) ** 2 for c in self._closes_bb) / len(self._closes_bb)
            std_bb = math.sqrt(max(var_bb, 0.0))
            bb_w = (4.0 * std_bb / mean_bb) if mean_bb > 0 else 0.0
            self._bb_widths.append(bb_w)
            less_eq = sum(1 for w in self._bb_widths if w <= bb_w)
            bb_width_pct = 100.0 * less_eq / len(self._bb_widths)
        else:
            bb_width_pct = 50.0

        # EMA50 normalized slope
        alpha50 = 2.0 / 51.0
        self._ema50 = close if self._ema50 is None else (alpha50 * close + (1.0 - alpha50) * self._ema50)
        self._ema50_hist.append(self._ema50)
        if len(self._ema50_hist) >= 6 and atr14 > 0:
            ema50_slope_norm = abs(self._ema50_hist[-1] - self._ema50_hist[0]) / (5.0 * atr14)
        else:
            ema50_slope_norm = 0.5

        # Rolling VWAP & crossings
        tp = (high + low + close) / 3.0
        vol = max(volume, 1e-8)
        self._pv_hist.append(tp * vol)
        self._v_hist.append(vol)
        vwap = sum(self._pv_hist) / sum(self._v_hist)
        self._above_vwap_hist.append(1 if close >= vwap else -1)
        vwap_crossings = sum(
            1
            for i in range(1, len(self._above_vwap_hist))
            if self._above_vwap_hist[i] != self._above_vwap_hist[i - 1]
        )

        # Weighted 0..100 score (only active after warmup)
        score = 0
        if self._bar_count >= max(self.adx_period * 2, self.bb_period):
            # 1. ATR compression (25 pts)
            if atr_ratio < 0.75:
                score += 25
            elif atr_ratio < 0.90:
                score += 15
            # 2. ADX weakness & slope (25 pts)
            if adx < 18.0:
                score += 15
            elif adx < 22.0:
                score += 8
            if adx_slope <= 0.0:
                score += 10
            # 3. BB Width compression (20 pts)
            if bb_width_pct < 20.0:
                score += 20
            elif bb_width_pct < 35.0:
                score += 10
            # 4. EMA50 flatness (15 pts)
            if ema50_slope_norm < 0.12:
                score += 15
            elif ema50_slope_norm < 0.25:
                score += 8
            # 5. VWAP crossings (15 pts)
            if vwap_crossings >= 4:
                score += 15
            elif vwap_crossings >= 2:
                score += 8

        # Breakout detector (vetoes sideways if trend expansion begins)
        outside = len(self._prior_highs) >= self.range_lookback and (close > range_high or close < range_low)
        self._consec_outside = (self._consec_outside + 1) if outside else 0
        range_breakout_active = (
            self._consec_outside >= 2
            or (outside and adx > self.breakout_adx)
            or adx >= 25.0
        )

        is_sideways = (score >= self.sideways_threshold) and (not range_breakout_active)

        # Strategy A: Range Rejection (sweep boundary + close back inside + wick rejection)
        candle_range = max(high - low, 1e-8)
        lower_wick = min(open_p, close) - low
        upper_wick = high - max(open_p, close)
        has_range = len(self._prior_highs) >= self.range_lookback and (range_high > range_low)

        sweep_buy = bool(
            is_sideways
            and has_range
            and adx < self.breakout_adx
            and low < range_low
            and close > range_low
            and (lower_wick / candle_range) >= 0.30
        )
        sweep_sell = bool(
            is_sideways
            and has_range
            and adx < self.breakout_adx
            and high > range_high
            and close < range_high
            and (upper_wick / candle_range) >= 0.30
        )

        # Update prior bar state
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        self._prior_highs.append(high)
        self._prior_lows.append(low)

        return RegimeSnapshot(
            adx=adx,
            adx_slope=adx_slope,
            bb_width_pct=bb_width_pct,
            atr14=atr14,
            atr_ratio=atr_ratio,
            ema50_slope_norm=ema50_slope_norm,
            vwap=vwap,
            vwap_crossings=vwap_crossings,
            range_high=range_high,
            range_low=range_low,
            range_mid=range_mid,
            live_range_score=score,
            is_sideways=is_sideways,
            range_breakout_active=range_breakout_active,
            sweep_buy=sweep_buy,
            sweep_sell=sweep_sell,
        )
