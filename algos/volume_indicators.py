"""Strictly causal volume indicators (Relative Volume Surge & Daily Session VWAP)."""

from __future__ import annotations

from collections import deque
from datetime import date
from typing import Optional

import pandas as pd


class CausalRVOL:
    """Strictly causal Relative Volume (RVOL) surge detector."""

    def __init__(self, window: int = 20, threshold: float = 1.2) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        self.window = window
        self.threshold = threshold
        self._vols: deque[float] = deque(maxlen=window)

    def update(self, volume: float) -> bool:
        """Update with a new closed bar volume and return True if volume > threshold * SMA(window)."""
        self._vols.append(float(volume))
        if len(self._vols) < self.window:
            return False
        mean_vol = sum(self._vols) / self.window
        if mean_vol <= 0.0:
            return False
        return float(volume) > self.threshold * mean_vol


class CausalSessionVWAP:
    """Strictly causal Daily Session VWAP resetting at 00:00 UTC."""

    def __init__(self) -> None:
        self._cur_date: Optional[date] = None
        self._cum_pv: float = 0.0
        self._cum_v: float = 0.0

    def update(
        self,
        dt: pd.Timestamp,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> int:
        """Update with a new closed bar and return +1 (close > vwap), -1 (close < vwap), or 0."""
        bar_date = pd.Timestamp(dt).date()
        if self._cur_date is None or bar_date != self._cur_date:
            self._cur_date = bar_date
            self._cum_pv = 0.0
            self._cum_v = 0.0

        tp = (float(high) + float(low) + float(close)) / 3.0
        v = float(volume)
        self._cum_pv += tp * v
        self._cum_v += v

        if self._cum_v <= 0.0:
            return 0
        vwap = self._cum_pv / self._cum_v
        if close > vwap:
            return 1
        if close < vwap:
            return -1
        return 0
