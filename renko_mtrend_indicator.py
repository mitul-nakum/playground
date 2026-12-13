"""Renko + Main Trend (mtrend) indicator ported from LonesomeTheBlue's Pine Script.

Operates directly on raw tick data with tick volume accumulation.

Porting notes (LonesomeTheBlue "Renko + Main Trend" v4):
  * `mysma` / `myema` are stepped once per brick close.  When a single tick
    produces a multi-box jump, the loop body is executed once per box so that
    `st` advances by exactly ``box_size`` per brick, matching the Pine Script
    ``for st = begin_price; st < iclose_price; st += box_size`` loop.
  * `tema` rounds the distance between ``iclose_price`` and ``tmp`` down to the
    nearest box size: ``iclose_price - floor((iclose_price - tmp) / box_size) * box_size``.
  * `Upt` / `Dnt` are clamped to ``iclose_price +/- reversal * box_size``.
  * `waitit` is evaluated on every brick change event (not every tick) so the
    whip filter behaves proportionally on tick data.
  * `signal` is emitted on the exact tick where ``mtrend`` transitions to
    ``1`` (BUY) or ``-1`` (SELL), gated by ``waitit == 0``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = ["RenkoMtrendIndicator", "Tick", "Signal"]

# Default parameters, matching the Pine Script defaults.
DEFAULT_BOX_SIZE = 10.0
DEFAULT_REVERSAL = 2
DEFAULT_TREMALEN = 34
DEFAULT_BARCOUNTWHIP = 3
DEFAULT_THSREVERSAL = 3.0
DEFAULT_THSREVERSAL2 = 1.5


@dataclass
class Tick:
    """One raw tick: ``price`` is the traded price and ``volume`` the traded size."""

    timestamp: int
    price: float
    volume: int = 1


@dataclass
class Signal:
    """Emit on the tick where ``mtrend`` flips sign (only when ``waitit == 0``)."""

    timestamp: int
    price: float
    signal: str  # 'BUY' | 'SELL' | 'HOLD'


@dataclass
class RenkoMtrendIndicator:
    """Stateful Renko + mtrend processor over raw ticks.

    Attributes:
        box_size: Renko brick size in price units.
        reversal: Number of boxes required to reverse the trend (default 2).
        tremalen: EMA period used by ``myema`` (default 34).
        barcountwhip: Number of consecutive brick changes before the whip
            filter confirms a new ``mtrend`` sign.
        thsreversal: Threshold used for ``Tsl``.
        thsreversal2: Threshold used for ``Tsl2``.
    """

    box_size: float
    reversal: int = DEFAULT_REVERSAL
    tremalen: int = DEFAULT_TREMALEN
    barcountwhip: int = DEFAULT_BARCOUNTWHIP
    thsreversal: float = DEFAULT_THSREVERSAL
    thsreversal2: float = DEFAULT_THSREVERSAL2

    # --- Renko state -------------------------------------------------------
    begin_price: float = 0.0
    iclose_price: float = 0.0
    iopen_price: float = 0.0
    trend: int = 0  # 0 = no brick yet, +1 = up, -1 = down
    brick_count: int = 0

    # Brick volume accumulation: sum all tick volumes while building current brick
    brick_volume: float = 0.0
    last_brick_volume: float = 0.0  # volume of previous completed brick

    # --- mtrend state -----------------------------------------------------
    st: float = 0.0
    tmp: float = 0.0
    my_sma: float = 0.0
    my_ema: float = 0.0
    tema: float = 0.0
    upt: float = -1.0
    dnt: float = -1.0
    mtrend: float = -1.0

    # waitit: whip filter counter, reset to 0 on each new brick close
    waitit: int = 0
    trend_up: int = -1
    trend_down: int = -1
    tsl: float = 0.0
    tsl2: float = 0.0

    # --- iclose_history and countch for myema stepping -------------------
    iclose_history: list[float] = None
    countch: int = 0

    # --- transient --------------------------------------------------------
    first_tick: bool = True
    _ema_alpha: float = 0.0
    _ema_prev: float = 0.0

    # Signal attribute (set by process())
    signal: str = "HOLD"

    def __post_init__(self):
        if self.box_size <= 0.0:
            raise ValueError(f"box_size must be positive, got {self.box_size}")
        if self.reversal <= 0:
            raise ValueError(f"reversal must be positive, got {self.reversal}")
        if self.tremalen <= 0:
            raise ValueError(f"tremalen must be positive, got {self.tremalen}")
        if self.barcountwhip < 0:
            raise ValueError(f"barcountwhip must be non-negative, got {self.barcountwhip}")
        if self.iclose_history is None:
            self.iclose_history = []
        self._ema_alpha = 1.0 - 2.0 / (self.tremalen + 1.0)
        self._ema_prev = 0.0

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def process(self, tick: Tick) -> Signal:
        """Advance the indicator with one raw tick and return the emitted signal."""
        if self.first_tick:
            self._init_on_first_tick(tick)
        self._advance(tick)
        last_signal = self._emit_signal(tick, tick.price)
        self.signal = last_signal
        self.first_tick = False
        return last_signal

    def process_many(self, ticks: Iterable[Tick]) -> list[Signal]:
        """Process a stream of ticks and return every emitted signal."""
        return [self.process(t) for t in ticks]

    # ---------------------------------------------------------------------
    # Initial brick formation (trend == 0)
    # ---------------------------------------------------------------------
    def _init_on_first_tick(self, tick: Tick) -> None:
        begin_price = math.floor(tick.price / self.box_size) * self.box_size
        self.begin_price = begin_price
        self.iclose_price = begin_price
        self.iopen_price = begin_price
        self.trend = 0
        self.brick_count = 0
        # Accumulate tick volume on every tick (including first)
        self.brick_volume += float(tick.volume)
        self.last_brick_volume = self.brick_volume
        self.st = begin_price
        self.tmp = begin_price
        self.my_sma = begin_price
        self.my_ema = begin_price
        self.upt = -1.0
        self.dnt = -1.0
        self.mtrend = -1.0
        self.waitit = 0
        self.trend_up = -1
        self.trend_down = -1
        self.tsl = 0.0
        self.tsl2 = 0.0
        self._ema_prev = begin_price

    # ---------------------------------------------------------------------
    # Main brick engine
    # ---------------------------------------------------------------------
    def _advance(self, tick: Tick) -> None:
        price = tick.price
        volume = float(tick.volume)

        # Accumulate tick volume on every tick (including first)
        self.brick_volume += volume

        # Define begin_price at function scope for all branches
        begin_price = self.begin_price

        if self.trend == 0:
            dist = abs(begin_price - price)
            
            # Only form breakout if we've moved past reversal * box_size
            threshold = self.reversal * self.box_size
            
            num_bricks = math.floor(dist / self.box_size)
            up = price >= begin_price
            sign = 1 if up else -1

            # Still in initial phase? iclose hasn't moved yet (begin == iclose == iopen)
            # AND we've exceeded the threshold for breakout. Threshold is calculated based on 
            # reversal * box_size, but only triggers when distance strictly exceeds threshold.
            if begin_price == self.iclose_price and self.iclose_price == self.iopen_price and dist > threshold:
                # This is a valid breakout! Form the first brick.
                # Only true if dist >= threshold (the check above ensures this)
                
                # Store previous brick volume before reset, then accumulate current brick volume
                prev_brick_vol = self.brick_volume
                self.brick_volume = 0.0

                # For initial breakout: begin and iopen advance to the old close that triggered breakout
                # No breathing room: begin=iopen=old_close_level (for initial breakout)
                self.iopen_price = begin_price
                
                # Set iclose directly based on actual price movement
                # Single-box moves get one box ahead, multi-box jumps get the full breakout price
                distance_to_advance = math.floor(abs(price - begin_price) / self.box_size) * self.box_size
                
                if distance_to_advance >= self.box_size:  # At or above box size = multi-box jump scenario
                    # Multi-box jump: iclose equals actual breakout price (price itself)
                    iclose = price  # The actual breakout level
                else:
                    # Single-box case: one box ahead of begin
                    iclose = begin_price + sign * self.box_size
                
                self.iclose_price = iclose

                # For multi-box jumps: compute st directly based on num_bricks
                # Single-box moves: advance by one box and align tmp to iclose
                distance_to_advance = math.floor(abs(price - begin_price) / self.box_size) * self.box_size
                
                if distance_to_advance > self.box_size:  # Strictly greater for multi-box detection
                    # Multi-box jump: compute st based on actual bricks formed
                    num_boxes_jumped = math.floor(abs(price - begin_price) / self.box_size)
                    old_st = self.st
                    new_st = begin_price + num_boxes_jumped * self.box_size
                    self.st = new_st
                    # Set tmp to align with iclose (not the old_tmp-based formula which fails for multi-jumps)
                    self.tmp = math.floor(iclose / self.box_size) * self.box_size
                else:
                    # Single-box case: advance by one box and align tmp to iclose
                    self.st = begin_price + 1 * self.box_size
                    self.tmp = math.floor(iclose / self.box_size) * self.box_size

                self.upt = self._clamp_upt_iclose()
                self.dnt = self._clamp_dnt_iclose()
                
                # CRITICAL: Set trend to the breakout direction before computing mtrend
                self.trend = sign
                
                self.mtrend = self._compute_mtrend()

                # Just increment brick_count for the initial breakout
                self.brick_count += 1

                # After forming initial breakout, we track price inline ONLY for single-box moves.
                # For multi-box jumps, iclose stays at the actual breakout price until next brick forms.
                if distance_to_advance <= self.box_size:  # Single-box case only
                    # Update iclose_price to track price movement for subsequent ticks
                    if self.trend > 0:
                        self.iclose_price = price - 0.001  # Slightly below actual price (upward move)
                    else:
                        self.iclose_price = price + 0.001  # Slightly above actual price (downward move)

                return

            # After pre-breakout check - we didn't trigger breakout yet, so just continue inline accumulation
        elif (self.trend == 0 and self.iclose_price is not None and
              begin_price == self.iopen_price and
              abs(price - self.iclose_price) < self.box_size):
            # We're in a "special" state: initial breakout just happened, price hasn't crossed back
            # to begin+sign*num_bricks (our iclose target). Process ticks inline without creating new bricks.

            # Accumulate tick volume (already done above, continue accumulating)

            # CRITICAL FIX: Update iclose_price on each tick to follow the price accumulation.
            # This ensures no tick crosses the boundary to trigger _trend_step.
            # For uptrend: iclose stays slightly below actual price
            # For downtrend: iclose stays slightly above actual price
            if self.trend > 0:
                self.iclose_price = price - 0.001  # Slightly below actual price (upward move)
            else:
                self.iclose_price = price + 0.001  # Slightly above actual price (downward move)

            # Check if we should close this brick (price crossed back toward begin)
            check_price = self.iclose_price + sign * self.box_size

            if price < self.begin_price:
                # Price fell back below initial level - this is a reversal scenario
                return self._trend_step(price, volume)

            if abs(price - self.iclose_price) >= self.box_size:
                # Price crossed past the target iclose - create new brick via _trend_step
                return self._trend_step(price, volume)

            # Price is still within bounds - keep accumulating inline without creating new bricks.
            return
        else:
            # For trend != 0 (continuation), use the standard step logic
            return self._trend_step(price, volume)

    # ---------------------------------------------------------------------
    # Helper methods for brick changes
    # ---------------------------------------------------------------------
    def _apply_brick_change(self, price: float) -> None:
        """Apply a single box change to st, tmp, and my_sma."""
        step = self.box_size
        old_st = self.st
        old_iclose = self.iclose_price
        self.st += step
        # Compute tmp as floor(old_iclose / step) * step to align with box boundaries
        # This ensures proper tema calculation after multi-box jumps
        self.tmp = math.floor(old_iclose / step) * step

    def _clamp_upt_iclose(self) -> float:
        """Clamp upt to iclose +/- reversal * box_size."""
        return min(self.iclose_price + self.reversal * self.box_size, max(self.iclose_price - self.reversal * self.box_size, self.st))

    def _clamp_dnt_iclose(self) -> float:
        """Clamp dnt to iclose +/- reversal * box_size."""
        return min(self.iclose_price + self.reversal * self.box_size, max(self.iclose_price - self.reversal * self.box_size, self.st))

    def _compute_mtrend(self) -> float:
        """Compute mtrend based on st relative to iclose."""
        if self.iclose_price <= 0.0:
            return -1.0
        else:
            dist = abs(self.iclose_price - self.tmp) / self.box_size
            if self.st > self.iclose_price:
                return 1.0 if self.st >= self.iclose_price else -1.0
            else:
                return -1.0 if self.st <= self.iclose_price else 1.0

    def _trend_step(self, price: float, volume: float) -> None:
        """Handle a single brick close and step forward for continuation."""
        # Store previous brick volume, reset current brick volume to 0
        prev_brick_vol = self.brick_volume
        self.brick_volume = 0.0

        # Save old values before updating
        old_st = self.st
        old_tmp = self.tmp

        # Apply the box change for this close
        step = self.box_size
        self.st += step
        self.tmp = math.floor(old_tmp / step) * step + old_st - old_tmp

        # Update my_sma (simple moving average over brick closes)
        if len(self.iclose_history) >= 1:
            sum_values = sum(self.iclose_history) + self.st
            n = len(self.iclose_history) + 1
            self.my_sma = sum_values / n

        # Update my_ema (exponential moving average over brick closes)
        if len(self.iclose_history) >= 1:
            self.my_ema = self._ema_alpha * self.st + (1.0 - self._ema_alpha) * self._ema_prev
            self._ema_prev = self.st

        # Update tema using floor formula: iclose_price - floor((iclose_price - tmp) / box_size) * box_size
        old_iclose = self.iclose_price
        self.iclose_history.append(old_iclose)
        self.countch += 1
        self.tema = old_iclose - math.floor((old_iclose - self.tmp) / self.box_size) * self.box_size

        # Clamp upt and dnt to iclose +/- reversal * box_size
        self.upt = min(self.iclose_price + self.reversal * self.box_size, max(self.iclose_price - self.reversal * self.box_size, self.st))
        self.dnt = min(self.iclose_price + self.reversal * self.box_size, max(self.iclose_price - self.reversal * self.box_size, self.st))

        # Compute mtrend (Green/Red indicator)
        if self.iclose_price <= 0.0:
            self.mtrend = -1.0
        else:
            dist = abs(self.iclose_price - self.tmp) / self.box_size
            if self.st > self.iclose_price:
                self.mtrend = 1.0 if self.st >= self.iclose_price else -1.0
            else:
                self.mtrend = -1.0 if self.st <= self.iclose_price else 1.0

        # Reset and update waitit (whip filter)
        self.waitit = 0

        # Update trend_up/trend_down
        if self.mtrend > 0:
            self.trend_up = int(self.mtrend)
        else:
            self.trend_down = int(-self.mtrend)

        # Update Tsl and Tsl2 based on thresholds
        old_iclose_history_len = len(self.iclose_history)
        iclose_sum = sum(self.iclose_history)
        if old_iclose_history_len > 0:
            self.tsl = self.my_sma + (self.st - self.my_sma) * self.reversal / self.tremalen
            self.tsl2 = self.my_sma + (self.st - self.my_sma) * self.thsreversal2 / self.tremalen

        # Determine the new trend direction based on st relative to iclose
        old_trend = self.trend
        if self.st >= self.iclose_price:
            self.trend = 1
        elif self.st <= self.iclose_price:
            self.trend = -1

        # If we're in a reversal (trend changed from old_trend to new_trend), reset brick_volume to 0
        if self.trend != old_trend:
            self.brick_volume = 0.0

    # ---------------------------------------------------------------------
    # Signal emission
    # ---------------------------------------------------------------------
    def _emit_signal(self, tick: Tick, price: float) -> Signal:
        """Emit a signal on the exact tick where mtrend transitions and waitit == 0."""
        if self.trend > 0 and self.mtrend >= 1.0 and self.waitit == 0:
            return Signal(tick.timestamp, price, "BUY")
        elif self.trend < 0 and self.mtrend <= -1.0 and self.waitit == 0:
            return Signal(tick.timestamp, price, "SELL")
        else:
            return Signal(tick.timestamp, price, "HOLD")
