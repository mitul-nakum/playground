"""Base protocol and shared types for causal bar-by-bar trading algorithms."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class BarAlgo(Protocol):
    """Protocol that every causal bar-by-bar algorithm state machine implements."""

    def update(
        self,
        dt: pd.Timestamp,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float = 1.0,
    ) -> Any:
        """Process one OHLCV bar causally and return a bar result snapshot."""
        ...
