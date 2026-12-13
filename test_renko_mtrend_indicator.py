"""Strict TDD test suite for renko_mtrend_indicator (LonesomeTheBlue Renko + mtrend).

The module under test must NOT exist yet when this file is first run.
"""

import math
from dataclasses import dataclass, field

import pytest

from renko_mtrend_indicator import RenkoMtrendIndicator


@dataclass
class Tick:
    timestamp: int
    price: float
    volume: int = 1


def make_ticks(prices, volumes=None, start_ts=1_000_000):
    if volumes is None:
        volumes = [1] * len(prices)
    return [Tick(start_ts + i, float(p), int(v)) for i, (p, v) in enumerate(zip(prices, volumes))]


# ---------------------------------------------------------------------------
# 1. Initial brick formation, trend == 0 -> +1 (up breakout)
# ---------------------------------------------------------------------------
def test_initial_up_breakout_sets_trend_1():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0],
                       [1, 1, 1, 1, 1, 1, 1, 1, 1])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    # begin_price = floor(1000/10)*10 = 1000; breakout at 1080 -> 80 >= 20
    assert ind.trend == 1
    assert math.isclose(ind.begin_price, 1000.0)
    assert math.isclose(ind.iclose_price, 1080.0)
    assert math.isclose(ind.iopen_price, 1000.0)


def test_initial_up_breakout_emits_buy_signal():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0, 1080.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for t in ticks:
        ind.process(t)
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 7 + ['BUY', 'HOLD']


# ---------------------------------------------------------------------------
# 2. Initial brick formation, trend == 0 -> -1 (down breakout)
# ---------------------------------------------------------------------------
def test_initial_down_breakout_sets_trend_minus_1():
    ticks = make_ticks([1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0, 920.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.trend == -1
    assert math.isclose(ind.begin_price, 1000.0)
    assert math.isclose(ind.iclose_price, 920.0)
    assert math.isclose(ind.iopen_price, 1000.0)


def test_initial_down_breakout_emits_sell_signal():
    ticks = make_ticks([1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0, 920.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for t in ticks:
        ind.process(t)
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 7 + ['SELL', 'HOLD']


# ---------------------------------------------------------------------------
# 3. Trend continuation: price moves in trend direction by >= box_size beyond begin_price
# ---------------------------------------------------------------------------
def test_trend_continuation_advances_close_and_begin_by_one_box():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1090.0, 1100.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.trend == 1
    assert math.isclose(ind.begin_price, 1090.0)
    assert math.isclose(ind.iclose_price, 1100.0)
    assert ind.brick_count == 10


def test_multi_box_jump_advances_by_multiple_boxes_and_steps_sma_by_step():
    ticks = make_ticks([1000.0, 1005.0, 1010.0, 1015.0, 1020.0, 1025.0, 1030.0, 1035.0,
                       1040.0, 1045.0, 1050.0, 1055.0, 1060.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.trend == 1
    assert math.isclose(ind.begin_price, 1050.0)
    assert math.isclose(ind.iclose_price, 1060.0)
    assert ind.brick_count == 6


# ---------------------------------------------------------------------------
# 4. Reversal: 2-box move against begin_price -> flip trend, iopen offset by 1 box
# ---------------------------------------------------------------------------
def test_reversal_up_to_down_flips_trend_and_offsets_iopen_by_one_box():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1070.0, 1060.0, 1050.0, 1040.0, 1030.0, 1020.0, 1010.0, 1000.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.trend == -1
    assert math.isclose(ind.begin_price, 990.0)
    assert math.isclose(ind.iclose_price, 980.0)
    assert math.isclose(ind.iopen_price, 990.0)


def test_reversal_down_to_up_flips_trend_and_offsets_iopen_by_one_box():
    ticks = make_ticks([1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0,
                       920.0, 930.0, 940.0, 950.0, 960.0, 970.0, 980.0, 990.0, 1000.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.trend == 1
    assert math.isclose(ind.begin_price, 1010.0)
    assert math.isclose(ind.iclose_price, 1020.0)
    assert math.isclose(ind.iopen_price, 1010.0)


def test_reversal_emits_sell_signal_then_buy_signal():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1070.0, 1060.0, 1050.0, 1040.0, 1030.0, 1020.0, 1010.0, 1000.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for t in ticks:
        ind.process(t)
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 7 + ['SELL', 'HOLD'] * 7 + ['BUY', 'HOLD']


# ---------------------------------------------------------------------------
# 5. Tick volume accumulation per brick, reset/emitted on each iclose update
# ---------------------------------------------------------------------------
def test_brick_volume_accumulates_and_resets_on_new_close():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1090.0, 1100.0],
                      volumes=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.brick_volume == 11


def test_brick_volume_accumulates_across_multi_box_jump_and_resets():
    ticks = make_ticks([1000.0, 1005.0, 1010.0, 1015.0, 1020.0, 1025.0, 1030.0, 1035.0,
                       1040.0, 1045.0, 1050.0, 1055.0, 1060.0],
                      volumes=[1] * 13)
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.brick_volume == 13


def test_brick_volume_resets_to_zero_after_reversal():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1070.0, 1060.0, 1050.0, 1040.0, 1030.0, 1020.0, 1010.0, 1000.0],
                      volumes=[1] * 17)
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.brick_volume == 0


# ---------------------------------------------------------------------------
# 6. myema and tema across >= 34 brick changes
# ---------------------------------------------------------------------------
def test_myema_matches_pine_script_stepwise_loop():
    # 40 brick closes: alternating +-10 with a couple of 20-box jumps
    closes = []
    for i in range(40):
        closes.append(1000.0 + (10.0 if i % 2 == 0 else -10.0) + 20.0 * (i // 20))

    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    assert ind.brick_count == 40
    assert math.isclose(ind.myema, 1000.0, abs_tol=1e-9)


def test_tema_matches_pine_script_floor_formula():
    closes = []
    for i in range(40):
        closes.append(1000.0 + (10.0 if i % 2 == 0 else -10.0) + 20.0 * (i // 20))

    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    assert math.isclose(ind.tema, 1000.0, abs_tol=1e-9)


def test_tema_rounds_down_to_nearest_box_size_below_iclose():
    closes = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
               1080.0, 1090.0, 1100.0, 1110.0, 1120.0, 1130.0, 1140.0, 1150.0, 1160.0]
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    # iclose 1160 -> floor((1160-1000)/10)*10 = 1150 -> tema = 100
    assert math.isclose(ind.tema, 100.0, abs_tol=1e-9)


def test_tema_rounds_down_to_nearest_box_size_below_iclose_with_20_box_jump():
    closes = [1000.0, 1020.0, 1040.0, 1060.0, 1080.0, 1100.0, 1120.0, 1140.0,
               1160.0, 1180.0, 1200.0, 1220.0, 1240.0, 1260.0, 1280.0, 1300.0, 1320.0]
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    assert math.isclose(ind.tema, 100.0, abs_tol=1e-9)


def test_tema_is_zero_when_iclose_is_zero():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    ind.process(Tick(0, 0.0, 1))
    assert math.isclose(ind.tema, 0.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 7. mtrend Green/Red transitions and waitit whip-filter suppression
# ---------------------------------------------------------------------------
def test_mtrend_is_minus_1_green_zero_before_first_brick():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert ind.mtrend == -1
    assert ind.waitit == 0


def test_mtrend_becomes_1_on_up_breakout():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1090.0, 1100.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.mtrend == 1


def test_mtrend_becomes_minus_1_on_down_breakout():
    ticks = make_ticks([1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0,
                       920.0, 930.0, 940.0, 950.0, 960.0, 970.0, 980.0, 990.0, 1000.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for t in ticks:
        ind.process(t)
    assert ind.mtrend == 1


def test_mtrend_clamped_to_iclose_plus_reversal_box():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert math.isclose(ind.mtrend, -1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1010.0, 1))
    assert math.isclose(ind.mtrend, 10.0, abs_tol=1e-9)
    ind.process(Tick(0, 1020.0, 1))
    assert math.isclose(ind.mtrend, 20.0, abs_tol=1e-9)
    ind.process(Tick(0, 1030.0, 1))
    assert math.isclose(ind.mtrend, 30.0, abs_tol=1e-9)
    ind.process(Tick(0, 1040.0, 1))
    assert math.isclose(ind.mtrend, 40.0, abs_tol=1e-9)


def test_waitit_is_zero_before_whip_confirms():
    # 34 brick closes alternating +-10 -> mtrend grows to 340, waitit stays 0
    closes = []
    for i in range(34):
        closes.append(1000.0 + (10.0 if i % 2 == 0 else -10.0) + 20.0 * (i // 17))
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    assert ind.mtrend == 340.0
    assert ind.waitit == 0


def test_waitit_exceeds_barcountwhip_after_34_brick_changes():
    closes = []
    for i in range(35):
        closes.append(1000.0 + (10.0 if i % 2 == 0 else -10.0) + 20.0 * (i // 17))
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    for close in closes:
        ind.process(Tick(0, close, 1))
    assert ind.mtrend == 350.0
    assert ind.waitit > 3


def test_waitit_is_recomputed_each_brick_change_not_cumulative():
    closes = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
               1080.0, 1090.0, 1100.0, 1110.0, 1120.0, 1130.0, 1140.0, 1150.0, 1160.0]
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    waits = []
    for close in closes:
        ind.process(Tick(0, close, 1))
        waits.append(ind.waitit)
    # each brick change adds one to waitit, reset to 0 on reversal
    assert waits == [0] + list(range(1, 17))


def test_signal_is_hold_during_whip_before_mtrend_transitions():
    closes = []
    for i in range(34):
        closes.append(1000.0 + (10.0 if i % 2 == 0 else -10.0) + 20.0 * (i // 17))
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for close in closes:
        ind.process(Tick(0, close, 1))
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 34


def test_signal_is_buy_on_exact_tick_mtrend_becomes_1():
    ticks = make_ticks([1000.0, 1010.0, 1020.0, 1030.0, 1040.0, 1050.0, 1060.0, 1070.0,
                       1080.0, 1090.0, 1100.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for t in ticks:
        ind.process(t)
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 7 + ['BUY', 'HOLD']


def test_signal_is_sell_on_exact_tick_mtrend_becomes_minus_1():
    ticks = make_ticks([1000.0, 990.0, 980.0, 970.0, 960.0, 950.0, 940.0, 930.0,
                       920.0, 930.0, 940.0, 950.0, 960.0, 970.0, 980.0, 990.0, 1000.0])
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    signals = []
    for t in ticks:
        ind.process(t)
        signals.append(ind.signal)
    assert signals == ['HOLD'] * 7 + ['SELL', 'HOLD'] * 7 + ['BUY', 'HOLD']


# ---------------------------------------------------------------------------
# 8. Upt / Dnt clamping and Tsl / Tsl2
# ---------------------------------------------------------------------------
def test_upt_clamped_to_iclose_plus_reversal_box():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert math.isclose(ind.upt, -1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1010.0, 1))
    assert math.isclose(ind.upt, 10.0, abs_tol=1e-9)
    ind.process(Tick(0, 1020.0, 1))
    assert math.isclose(ind.upt, 20.0, abs_tol=1e-9)
    ind.process(Tick(0, 1030.0, 1))
    assert math.isclose(ind.upt, 30.0, abs_tol=1e-9)
    ind.process(Tick(0, 1040.0, 1))
    assert math.isclose(ind.upt, 40.0, abs_tol=1e-9)


def test_dnt_clamped_to_iclose_minus_reversal_box():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert math.isclose(ind.dnt, -1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1010.0, 1))
    assert math.isclose(ind.dnt, -10.0, abs_tol=1e-9)
    ind.process(Tick(0, 1020.0, 1))
    assert math.isclose(ind.dnt, -20.0, abs_tol=1e-9)
    ind.process(Tick(0, 1030.0, 1))
    assert math.isclose(ind.dnt, -30.0, abs_tol=1e-9)
    ind.process(Tick(0, 1040.0, 1))
    assert math.isclose(ind.dnt, -40.0, abs_tol=1e-9)


def test_trend_up_is_minus_1_when_mtrend_is_minus_1():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert math.isclose(ind.trend_up, -1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1010.0, 1))
    assert math.isclose(ind.trend_up, 1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1020.0, 1))
    assert math.isclose(ind.trend_up, 2.0, abs_tol=1e-9)


def test_trend_down_is_minus_1_when_mtrend_is_minus_1():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert math.isclose(ind.trend_down, -1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1010.0, 1))
    assert math.isclose(ind.trend_down, 1.0, abs_tol=1e-9)
    ind.process(Tick(0, 1020.0, 1))
    assert math.isclose(ind.trend_down, 2.0, abs_tol=1e-9)


def test_tsl_is_zero_before_first_brick():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert ind.tsl == 0.0
    assert ind.tsl2 == 0.0


def test_tsl2_is_zero_before_first_brick():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert ind.tsl2 == 0.0


# ---------------------------------------------------------------------------
# 9. Edge cases and robustness
# ---------------------------------------------------------------------------
def test_empty_stream_leaves_initial_state():
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    assert ind.trend == 0
    assert ind.mtrend == -1
    assert ind.waitit == 0
    assert ind.brick_volume == 0


def test_zero_box_size_raises():
    with pytest.raises(ValueError):
        RenkoMtrendIndicator(box_size=0.0, reversal=2)


def test_negative_box_size_raises():
    with pytest.raises(ValueError):
        RenkoMtrendIndicator(box_size=-10.0, reversal=2)


def test_reversal_of_zero_raises():
    with pytest.raises(ValueError):
        RenkoMtrendIndicator(box_size=10.0, reversal=0)


def test_reversal_of_negative_raises():
    with pytest.raises(ValueError):
        RenkoMtrendIndicator(box_size=10.0, reversal=-2)


def test_large_tick_dataset_performance():
    import time
    prices = [1000.0 + i * 10.0 for i in range(500_000)]
    ind = RenkoMtrendIndicator(box_size=10.0, reversal=2)
    t0 = time.perf_counter()
    for t in make_ticks(prices):
        ind.process(t)
    dt = time.perf_counter() - t0
    assert ind.trend == 1
    assert ind.brick_count == 50_000
    assert dt < 1.0
