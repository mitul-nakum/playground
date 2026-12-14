"""Unit and prefix-causality tests for GKXauusdSniperState."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from algos.base import BarAlgo
from algos.gk_xauusd_sniper import GKXauusdSniperState


def _make_synthetic_bars(n: int = 120) -> list[tuple[pd.Timestamp, float, float, float, float]]:
    bars = []
    t0 = pd.Timestamp("2025-01-02 00:00:00")
    price = 2600.0
    for i in range(n):
        # Create a downtrend then strong uptrend then chop
        if i < 40:
            delta = -2.0 + 0.5 * math.sin(i * 0.4)
        elif i < 85:
            delta = 3.0 + 0.8 * math.sin(i * 0.3)
        else:
            delta = 0.4 * math.sin(i * 1.1)
        o = price
        c = price + delta
        h = max(o, c) + 1.2
        l = min(o, c) - 1.2
        bars.append((t0 + pd.Timedelta(minutes=15 * i), o, h, l, c))
        price = c
    return bars


class TestGKXauusdSniper(unittest.TestCase):
    def test_protocol_compliance(self) -> None:
        algo = GKXauusdSniperState()
        self.assertIsInstance(algo, BarAlgo)

    def test_prefix_causality_invariance(self) -> None:
        bars = _make_synthetic_bars(100)
        full_algo = GKXauusdSniperState()
        full_results = [full_algo.update(dt, o, h, l, c) for dt, o, h, l, c in bars]

        for cutoff in (10, 35, 60, 85):
            prefix_algo = GKXauusdSniperState()
            prefix_results = [
                prefix_algo.update(dt, o, h, l, c) for dt, o, h, l, c in bars[: cutoff + 1]
            ]
            self.assertEqual(prefix_results[-1], full_results[cutoff])

    def test_signals_and_tp_fire_causally(self) -> None:
        bars = _make_synthetic_bars(120)
        algo = GKXauusdSniperState(tp_move=11.0)
        results = [algo.update(dt, o, h, l, c) for dt, o, h, l, c in bars]

        buys = [r for r in results if r.final_buy]
        sells = [r for r in results if r.final_sell]
        tps = [r for r in results if r.buy_tp or r.sell_tp]

        self.assertGreater(len(buys), 0, "Expected at least one GK BUY signal")
        self.assertGreater(len(sells), 0, "Expected at least one GK SELL signal")
        self.assertGreater(len(tps), 0, "Expected at least one TP hit")

        # Verify TP never fires on the same bar as entry
        for r in results:
            if r.final_buy or r.final_sell:
                self.assertFalse(r.buy_tp)
                self.assertFalse(r.sell_tp)


if __name__ == "__main__":
    unittest.main()
