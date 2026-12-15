"""Causal Python implementation of Footprint Delta Auction Map [BullByte] (FDAM).

Implements the Pine Script v6 indicator strictly causally bar-by-bar with O(1)
per-bar updates (bounded deques for rolling windows):
  - Tier 2 Intrabar Reconstruction (1m sub-bar close-in-range pressure) with
    automatic Tier 1 single-bar OHLCV proxy fallback
  - Outlier-capped robust ATR (Wilder RMA) with minimum % floor
  - Percentile-bounded dynamic Sizing Unit (auto 10th-90th % band or manual)
  - Confluence Ladder (Session Mid/High/Low, PDH/PDL, WkH/WkL, Round Numbers)
  - Initial Balance (IB) day-type classifier (Trend / Balance / Neutral)
  - Composite Score (60% Fingerprint + 40% Ladder) and Qualification Criteria
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

import pandas as pd


def _percentile_nearest_rank(values: Sequence[float], pct: float) -> float | None:
    """TradingView ta.percentile_nearest_rank equivalent."""
    n = len(values)
    if n == 0:
        return None
    sorted_vals = sorted(values)
    idx = max(0, min(n - 1, math.ceil(pct / 100.0 * n) - 1))
    return sorted_vals[idx]


def _median(values: Sequence[float]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


@dataclass(frozen=True)
class FDAMBarResult:
    """Snapshot of FDAM state at the close of a single bar."""

    dt: pd.Timestamp
    act_tier: int
    u_delta: float
    fp_score: float
    ladder_score: float
    ladder_hits: int
    ladder_top: str
    composite: float
    eff_thresh: float
    ib_verdict: str
    ib_formed: bool
    signal_ready: bool
    atr_robust: float
    sizing_unit: float
    eff_k2: float
    raw_long: bool
    raw_short: bool
    fire_long: bool
    fire_short: bool
    htf_long_ok: bool
    htf_short_ok: bool


class FDAMAuctionMapState:
    """Strictly causal bar-by-bar state machine for Footprint Delta Auction Map."""

    def __init__(
        self,
        mintick: float = 0.01,
        use_ltf: bool = True,
        atr_len: int = 14,
        atr_robust_len: int = 30,
        atr_outlier_mult: float = 2.5,
        min_atr_pct: float = 0.05,
        norm_len: int = 30,
        ib_bars: int = 6,
        ib_look: int = 20,
        tol_pct: float = 1.2,
        use_pdhl: bool = True,
        use_wkhl: bool = True,
        use_rnd: bool = True,
        rnd_step: float = 50.0,
        thresh: float = 58.0,
        min_delta: float = 35.0,
        min_body: float = 0.50,
        min_ladder: int = 2,
        cd_bars: int = 20,
        confirm_next: bool = False,
        use_dyn_ext: bool = True,
        vol_len: int = 50,
        k1: float = 1.5,
        k2: float = 2.5,
        k3: float = 1.5,
        size_lookback: int = 100,
        auto_size_band: bool = True,
        size_band_lookback: int = 500,
        size_min_pct: float = 0.15,
        size_max_pct: float = 0.55,
    ) -> None:
        self.mintick = mintick
        self.use_ltf = use_ltf
        self.atr_len = atr_len
        self.atr_robust_len = atr_robust_len
        self.atr_outlier_mult = atr_outlier_mult
        self.min_atr_pct = min_atr_pct
        self.norm_len = norm_len
        self.ib_bars = ib_bars
        self.ib_look = ib_look
        self.tol_pct = tol_pct
        self.use_pdhl = use_pdhl
        self.use_wkhl = use_wkhl
        self.use_rnd = use_rnd
        self.rnd_step = rnd_step
        self.thresh = thresh
        self.min_delta = min_delta
        self.min_body = min_body
        self.min_ladder = min_ladder
        self.cd_bars = cd_bars
        self.confirm_next = confirm_next
        self.use_dyn_ext = use_dyn_ext
        self.vol_len = vol_len
        self.k1 = k1
        self.k2 = k2
        self.k3 = k3
        self.size_lookback = size_lookback
        self.auto_size_band = auto_size_band
        self.size_band_lookback = size_band_lookback
        self.size_min_pct = size_min_pct
        self.size_max_pct = size_max_pct

        # Rolling buffers
        self._abs_t2_hist: deque[float] = deque(maxlen=norm_len)
        self._abs_t1_hist: deque[float] = deque(maxlen=norm_len)
        self._tr_hist: deque[float] = deque(maxlen=atr_robust_len)
        self._atr_hist_vol: deque[float] = deque(maxlen=vol_len)
        self._atr_hist_size: deque[float] = deque(maxlen=size_lookback)
        self._atr_pct_hist: deque[float] = deque(maxlen=size_band_lookback)

        # Wilder RMA state for ATR
        self._prev_close: float | None = None
        self._rma_atr: float | None = None
        self._rma_init_buf: list[float] = []

        # Session / PD / Weekly tracking (UTC daily & ISO weekly)
        self._cur_day: object | None = None
        self._cur_week: tuple[int, int] | None = None
        self._sess_high: float = -math.inf
        self._sess_low: float = math.inf
        self._pd_high: float | None = None
        self._pd_low: float | None = None
        self._wk_cur_high: float = -math.inf
        self._wk_cur_low: float = math.inf
        self._wk_high: float | None = None
        self._wk_low: float | None = None

        # Initial Balance state
        self._ib_high: float = -math.inf
        self._ib_low: float = math.inf
        self._ib_cnt: int = 0
        self._ib_formed: bool = False
        self._ib_verdict: str = "Neutral Day"
        self._ib_adj: float = 0.0
        self._ib_w: deque[float] = deque(maxlen=ib_look)

        # Native Pine trade & cooldown state
        self._bar_idx: int = -1
        self._cd_count: int = 0
        self._in_trade: bool = False
        self._pos_dir: int = 0  # 1 long, -1 short, 0 flat
        self._pos_t2: float = 0.0
        self._pos_sl: float = 0.0
        self._pending_l: bool = False
        self._pending_s: bool = False
        self._pending_bar: int = -1

    def _proximity(self, src: float, lvl: float, tol: float) -> float:
        dist = abs(lvl - src)
        return 1.0 - dist / tol if dist <= tol else 0.0

    def _ladder_calc(self, src: float) -> tuple[float, int, str]:
        tol = src * (self.tol_pct / 100.0)
        max_p = 0.0
        raw_s = 0.0
        hits = 0
        top_l = "none"
        top_w = 0.0

        poc_lvl = 0.5 * (self._sess_high + self._sess_low)
        vah_lvl = self._sess_high * 0.999
        val_lvl = self._sess_low * 1.001

        levels: list[tuple[str, float, float]] = [
            ("Session Mid", poc_lvl, 2.5),
            ("Upper Session Ref", vah_lvl, 2.0),
            ("Lower Session Ref", val_lvl, 2.0),
            ("Session High", self._sess_high, 2.0),
            ("Session Low", self._sess_low, 2.0),
        ]
        if self.use_pdhl and self._pd_high is not None:
            levels.append(("Prior Day High", self._pd_high, 3.0))
        if self.use_pdhl and self._pd_low is not None:
            levels.append(("Prior Day Low", self._pd_low, 3.0))
        if self.use_wkhl and self._wk_high is not None:
            levels.append(("Weekly High", self._wk_high, 3.0))
        if self.use_wkhl and self._wk_low is not None:
            levels.append(("Weekly Low", self._wk_low, 3.0))
        if self.use_rnd and self.rnd_step > 0:
            rnd_lvl = math.floor(src / self.rnd_step + 0.5) * self.rnd_step
            levels.append(("Round Number", rnd_lvl, 1.0))

        for name, lvl, w in levels:
            p = self._proximity(src, lvl, tol)
            max_p += w
            if p > 0.0:
                raw_s += w * p
                hits += 1
                if w > top_w:
                    top_w = w
                    top_l = name

        norm = min(100.0, raw_s / max_p * 100.0) if max_p > 0.0 else 0.0
        return norm, hits, top_l

    def update(
        self,
        dt: pd.Timestamp,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float = 1.0,
        sub_bars: Sequence[tuple[float, float, float, float]] | None = None,
        htf_long_ok: bool = True,
        htf_short_ok: bool = True,
    ) -> FDAMBarResult:
        """Process one OHLCV bar causally and return FDAMBarResult."""
        self._bar_idx += 1

        # 1. Session & Weekly rollover
        day_key = dt.date()
        iso = dt.isocalendar()
        week_key = (int(iso.year), int(iso.week))

        is_first_bar_of_session = self._cur_day is None or day_key != self._cur_day
        if is_first_bar_of_session:
            if self._cur_day is not None:
                self._pd_high = self._sess_high
                self._pd_low = self._sess_low
            self._cur_day = day_key
            self._sess_high = high
            self._sess_low = low
            # Reset IB
            self._ib_high = high
            self._ib_low = low
            self._ib_cnt = 1
            self._ib_formed = False
            self._ib_verdict = "Neutral Day"
            self._ib_adj = 0.0
        else:
            if high > self._sess_high:
                self._sess_high = high
            if low < self._sess_low:
                self._sess_low = low
            if not self._ib_formed:
                if high > self._ib_high:
                    self._ib_high = high
                if low < self._ib_low:
                    self._ib_low = low
                self._ib_cnt += 1
                if self._ib_cnt >= self.ib_bars:
                    self._ib_formed = True
                    ib_range = self._ib_high - self._ib_low
                    if len(self._ib_w) >= 3:
                        med = _median(list(self._ib_w))
                        rat = ib_range / med if med > 0.0 else 1.0
                        if rat >= 1.25:
                            self._ib_verdict = "Trend Day"
                            self._ib_adj = 5.0
                        elif rat <= 0.75:
                            self._ib_verdict = "Balance Day"
                            self._ib_adj = -5.0
                        else:
                            self._ib_verdict = "Neutral Day"
                            self._ib_adj = 0.0
                    self._ib_w.append(ib_range)

        if self._cur_week is None or week_key != self._cur_week:
            if self._cur_week is not None:
                self._wk_high = self._wk_cur_high
                self._wk_low = self._wk_cur_low
            self._cur_week = week_key
            self._wk_cur_high = high
            self._wk_cur_low = low
        else:
            if high > self._wk_cur_high:
                self._wk_cur_high = high
            if low < self._wk_cur_low:
                self._wk_cur_low = low

        # 2. Tier 2 / Tier 1 Auction Pressure
        bar_rng = max(high - low, self.mintick)
        buy_pres = (close - low) / bar_rng * volume
        sell_pres = (high - close) / bar_rng * volume
        t1_delta = buy_pres - sell_pres
        self._abs_t1_hist.append(abs(t1_delta))
        max_t1 = max(self._abs_t1_hist) if self._abs_t1_hist else 0.0
        t1_norm = max(-100.0, min(100.0, t1_delta / max_t1 * 100.0)) if max_t1 > 0.0 else 0.0

        tier2_ok = False
        ltf_buy = 0.0
        ltf_sell = 0.0
        if self.use_ltf and sub_bars:
            tier2_ok = True
            for s_hi, s_lo, s_cl, s_vol in sub_bars:
                s_rng = max(s_hi - s_lo, self.mintick)
                ltf_buy += (s_cl - s_lo) / s_rng * s_vol
                ltf_sell += (s_hi - s_cl) / s_rng * s_vol
            t2_delta = ltf_buy - ltf_sell
            self._abs_t2_hist.append(abs(t2_delta))
            max_t2 = max(self._abs_t2_hist) if self._abs_t2_hist else 0.0
            t2_norm = max(-100.0, min(100.0, t2_delta / max_t2 * 100.0)) if max_t2 > 0.0 else 0.0
        else:
            self._abs_t2_hist.append(0.0)
            t2_norm = 0.0

        act_tier = 2 if tier2_ok else 1
        u_delta = t2_norm if tier2_ok else t1_norm

        # 3. Robust ATR & Fingerprint Score
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))

        self._tr_hist.append(tr)
        if len(self._tr_hist) >= self.atr_robust_len:
            tr_med = _percentile_nearest_rank(list(self._tr_hist), 50.0)
        else:
            tr_med = None
        tr_capped = min(tr, tr_med * self.atr_outlier_mult) if (tr_med is not None and tr_med > 0.0) else tr

        if self._rma_atr is None:
            self._rma_init_buf.append(tr_capped)
            if len(self._rma_init_buf) >= self.atr_len:
                self._rma_atr = sum(self._rma_init_buf) / self.atr_len
                rma_val = self._rma_atr
            else:
                rma_val = sum(self._rma_init_buf) / len(self._rma_init_buf)
        else:
            alpha = 1.0 / self.atr_len
            self._rma_atr = alpha * tr_capped + (1.0 - alpha) * self._rma_atr
            rma_val = self._rma_atr

        atr_floor = close * (self.min_atr_pct / 100.0)
        atr_robust = max(rma_val, atr_floor)

        body_ratio = abs(close - open_p) / bar_rng
        range_ratio = bar_rng / atr_robust if atr_robust > 0.0 else 1.0

        comp_a = abs(u_delta) / 100.0 * 40.0
        comp_b = min(1.0, body_ratio / 0.65) * 20.0 + min(1.0, range_ratio / 2.0) * 15.0
        if tier2_ok:
            tot_ltf = ltf_buy + ltf_sell
            comp_c = abs(ltf_buy - ltf_sell) / tot_ltf * 25.0 if tot_ltf > 0.0 else 12.5
        else:
            b_pos = (close - low) / bar_rng
            comp_c = abs(b_pos - 0.5) * 2.0 * 25.0

        fp_score = min(100.0, comp_a + comp_b + comp_c)
        fp_bull = u_delta > 0.0 and close > open_p
        fp_bear = u_delta < 0.0 and close < open_p

        # 4. Confluence Ladder
        ladder_score, ladder_hits, ladder_top = self._ladder_calc(close)

        # 5. Dynamic Sizing Unit
        self._atr_hist_vol.append(atr_robust)
        atr_baseline = sum(self._atr_hist_vol) / len(self._atr_hist_vol)
        vol_regime = atr_robust / atr_baseline if atr_baseline > 0.0 else 1.0
        vol_scalar = max(0.8, min(1.6, vol_regime))
        ib_scalar = 1.15 if self._ib_verdict == "Trend Day" else (0.85 if self._ib_verdict == "Balance Day" else 1.0)
        eff_k2 = max(self.k1 + 0.5, self.k2 * ib_scalar * vol_scalar) if self.use_dyn_ext else max(self.k1 + 0.5, self.k2)

        atr_pct = atr_robust / close * 100.0 if close > 0.0 else 0.0
        self._atr_pct_hist.append(atr_pct)
        if self.auto_size_band and len(self._atr_pct_hist) >= self.size_band_lookback:
            auto_min = _percentile_nearest_rank(list(self._atr_pct_hist), 10.0)
            auto_max = _percentile_nearest_rank(list(self._atr_pct_hist), 90.0)
            eff_min_pct = auto_min if auto_min is not None else self.size_min_pct
            eff_max_pct = max(auto_max, eff_min_pct + 0.05) if auto_max is not None else self.size_max_pct
        else:
            eff_min_pct = self.size_min_pct
            eff_max_pct = self.size_max_pct

        self._atr_hist_size.append(atr_robust)
        size_hi = max(self._atr_hist_size)
        size_lo = min(self._atr_hist_size)
        atr_pct_rank = (atr_robust - size_lo) / (size_hi - size_lo) if size_hi > size_lo else 0.5
        sizing_unit = close * (eff_min_pct + atr_pct_rank * (eff_max_pct - eff_min_pct)) / 100.0

        # 6. Composite Score & Raw Criteria
        composite = min(100.0, fp_score * 0.60 + ladder_score * 0.40)
        eff_thresh = self.thresh + self._ib_adj
        signal_ready = self._ib_formed and len(self._ib_w) >= 4

        crit_delta = abs(u_delta) >= self.min_delta
        crit_body = body_ratio >= self.min_body
        crit_confluence = ladder_hits >= self.min_ladder
        all_criteria = crit_delta and crit_body and crit_confluence

        raw_long = all_criteria and composite >= eff_thresh and fp_bull and htf_long_ok and signal_ready
        raw_short = all_criteria and composite >= eff_thresh and fp_bear and htf_short_ok and signal_ready

        # 7. Native Pine Trade State Machine (cooldown + single position)
        if self._cd_count > 0:
            self._cd_count -= 1

        if self._in_trade:
            if self._pos_dir == 1:
                ext_hit = high >= self._pos_t2
                inv_hit = low <= self._pos_sl
            else:
                ext_hit = low <= self._pos_t2
                inv_hit = high >= self._pos_sl

            if ext_hit and inv_hit and self._prev_close is not None:
                dist_ext = abs(self._prev_close - self._pos_t2)
                dist_inv = abs(self._prev_close - self._pos_sl)
                if dist_inv < dist_ext:
                    ext_hit = False
                else:
                    inv_hit = False

            if ext_hit or inv_hit:
                self._in_trade = False
                self._pos_dir = 0
                self._cd_count = self.cd_bars

        can_fire = (not self._in_trade) and (self._cd_count == 0)
        raw_fire_l = can_fire and raw_long
        raw_fire_s = can_fire and raw_short
        fire_l = False
        fire_s = False

        if self.confirm_next:
            if self._pending_l and self._bar_idx == self._pending_bar + 1 and self._prev_close is not None and close > self._prev_close and can_fire:
                fire_l = True
            if self._pending_s and self._bar_idx == self._pending_bar + 1 and self._prev_close is not None and close < self._prev_close and can_fire:
                fire_s = True
            if self._pending_l or self._pending_s:
                self._pending_l = False
                self._pending_s = False
            just_fired = fire_l or fire_s
            if raw_fire_l and not self._pending_l and not self._pending_s and not just_fired:
                self._pending_l = True
                self._pending_bar = self._bar_idx
            if raw_fire_s and not self._pending_l and not self._pending_s and not just_fired:
                self._pending_s = True
                self._pending_bar = self._bar_idx
        else:
            fire_l = raw_fire_l
            fire_s = raw_fire_s

        if fire_l or fire_s:
            self._in_trade = True
            self._pos_dir = 1 if fire_l else -1
            if fire_l:
                self._pos_t2 = close + eff_k2 * sizing_unit
                self._pos_sl = close - self.k3 * sizing_unit
            else:
                self._pos_t2 = close - eff_k2 * sizing_unit
                self._pos_sl = close + self.k3 * sizing_unit
            self._cd_count = 0

        self._prev_close = close

        return FDAMBarResult(
            dt=dt,
            act_tier=act_tier,
            u_delta=u_delta,
            fp_score=fp_score,
            ladder_score=ladder_score,
            ladder_hits=ladder_hits,
            ladder_top=ladder_top,
            composite=composite,
            eff_thresh=eff_thresh,
            ib_verdict=self._ib_verdict,
            ib_formed=self._ib_formed,
            signal_ready=signal_ready,
            atr_robust=atr_robust,
            sizing_unit=sizing_unit,
            eff_k2=eff_k2,
            raw_long=raw_long,
            raw_short=raw_short,
            fire_long=fire_l,
            fire_short=fire_s,
            htf_long_ok=htf_long_ok,
            htf_short_ok=htf_short_ok,
        )
