"""XAUUSD (Gold) configuration."""

from __future__ import annotations

from typing import Any

XAUUSD_CONFIG: dict[str, Any] = {
    "min_box_pct": 0.0015,
    "fee_per_unit": 0.35,
    "htf_minutes": 60,
    "macro_htf_minutes": 240,
    "macro_ema_period": 50,
    "er_threshold": 0.28,
    "stop_mode": "none",
}
