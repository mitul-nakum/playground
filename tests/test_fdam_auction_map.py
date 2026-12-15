"""Unit and prefix-causality tests for FDAMAuctionMapState."""

from __future__ import annotations

import math
import unittest

import pandas as pd

from algos.base import BarAlgo
from algos.fdam_auction_map import FDAMAuctionMapState


def _make_multiday_bars(
    days: int = 8,
    bars_per_day: int = 24,
    tf_minutes: int = 60,
) -> tuple[
    list[tuple[pd.Timestamp, float, float, float, float, float]],
    list[list[tuple[float, float, float, float]]],
]:
    bars = []
    sub_bars_all = []
    t0 = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    price = 2650.0
    idx = 0
    for d in range(days):
        for b in range(bars_per_day):
            dt = t0 + pd.Timedelta(minutes=tf_minutes * idx)
            # Strong directional waves so delta, body ratio, and confluence trigger
            wave = math.sin(idx * 0.25)
            delta = 8.0 if wave > 0.2 else (-8.0 if wave < -0.2 else 1.5)
            o = price
            c = price + delta
            h = max(o, c) + 1.5
            l = min(o, c) - 1.5
            vol = 100.0 + 20.0 * abs(wave)
            bars.append((dt, o, h, l, c, vol))

            # 4 synthetic sub-bars inside each bar
            subs = []
            sub_step = (c - o) / 4.0
            sp = o
            for k in range(4):
                sc = sp + sub_step
                sh = max(sp, sc) + 0.6
                sl = min(sp, sc) - 0.6
                subs.append((sh, sl, sc, vol / 4.0))
                sp = sc
            sub_bars_all.append(subs)

            price = c
            idx += 1
    return bars, sub_bars_all


class TestFDAMAuctionMap(unittest.TestCase):
    def test_protocol_compliance(self) -> None:
        algo = FDAMAuctionMapState()
        self.assertIsInstance(algo, BarAlgo)

    def test_prefix_causality_invariance_tier2(self) -> None:
        bars, subs = _make_multiday_bars(days=8, bars_per_day=24)
        full_algo = FDAMAuctionMapState(rnd_step=50.0)
        full_results = [
            full_algo.update(dt, o, h, l, c, v, sub_bars=sb)
            for (dt, o, h, l, c, v), sb in zip(bars, subs)
        ]

        for cutoff in (25, 72, 120, 165):
            prefix_algo = FDAMAuctionMapState(rnd_step=50.0)
            prefix_results = [
                prefix_algo.update(dt, o, h, l, c, v, sub_bars=sb)
                for (dt, o, h, l, c, v), sb in zip(bars[: cutoff + 1], subs[: cutoff + 1])
            ]
            self.assertEqual(prefix_results[-1], full_results[cutoff])

    def test_tier2_and_tier1_fallback(self) -> None:
        bars, subs = _make_multiday_bars(days=6, bars_per_day=24)
        algo_t2 = FDAMAuctionMapState()
        r_t2 = algo_t2.update(*bars[0], sub_bars=subs[0])
        self.assertEqual(r_t2.act_tier, 2)

        algo_t1 = FDAMAuctionMapState()
        r_t1 = algo_t1.update(*bars[0], sub_bars=None)
        self.assertEqual(r_t1.act_tier, 1)

    def test_ib_readiness_and_signals(self) -> None:
        bars, subs = _make_multiday_bars(days=10, bars_per_day=24)
        algo = FDAMAuctionMapState(rnd_step=50.0, min_ladder=1, thresh=50.0)
        results = [
            algo.update(dt, o, h, l, c, v, sub_bars=sb)
            for (dt, o, h, l, c, v), sb in zip(bars, subs)
        ]

        # First 3 days cannot be signal_ready (need >= 4 IB sessions completed)
        self.assertFalse(any(r.signal_ready for r in results[:72]))
        # Later days become signal_ready once IB forms
        self.assertTrue(any(r.signal_ready for r in results[120:]))

        fires = [r for r in results if r.fire_long or r.fire_short]
        self.assertGreater(len(fires), 0, "Expected at least one FDAM signal")


if __name__ == "__main__":
    unittest.main()
