"""TDD tests for portfolio equity curve alignment, aggregation, and correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from runners.run_portfolio_lab import (
    combine_equity_curves,
    compute_daily_correlation_matrix,
)


def test_combine_equity_curves_reduces_dd_on_negatively_correlated_curves():
    # Curve A (30m): goes up, then dips, then recovers
    idx_a = pd.date_range("2025-01-01", periods=10, freq="1D", tz="UTC")
    vals_a = [100.0, 105.0, 110.0, 99.0, 99.0, 105.0, 110.0, 115.0, 120.0, 125.0]
    curve_a = list(zip(idx_a, vals_a))

    # Curve B (4H): dips when A rises, rises when A dips
    idx_b = pd.date_range("2025-01-01", periods=10, freq="1D", tz="UTC")
    vals_b = [100.0, 95.0, 90.0, 105.0, 110.0, 108.0, 112.0, 115.0, 120.0, 125.0]
    curve_b = list(zip(idx_b, vals_b))

    res_a = combine_equity_curves({"A": curve_a}, weights={"A": 1.0})
    res_b = combine_equity_curves({"B": curve_b}, weights={"B": 1.0})
    res_eq = combine_equity_curves({"A": curve_a, "B": curve_b}, weights={"A": 0.5, "B": 0.5})

    assert res_eq["return_pct"] > 0.0
    assert res_eq["max_dd"] < max(res_a["max_dd"], res_b["max_dd"])


def test_portfolio_eq_identical_curves_matches_standalone():
    idx = pd.date_range("2025-01-01", periods=8, freq="1D", tz="UTC")
    vals = [100.0, 102.0, 104.0, 101.0, 103.0, 106.0, 108.0, 110.0]
    curve = list(zip(idx, vals))

    res_single = combine_equity_curves({"A": curve}, weights={"A": 1.0})
    res_eq = combine_equity_curves(
        {"A": curve, "B": curve, "C": curve},
        weights={"A": 1.0 / 3.0, "B": 1.0 / 3.0, "C": 1.0 / 3.0},
    )

    assert np.isclose(res_eq["return_pct"], res_single["return_pct"], atol=1e-6)
    assert np.isclose(res_eq["max_dd"], res_single["max_dd"], atol=1e-6)


def test_daily_correlation_matrix_symmetric_with_ones_on_diagonal():
    idx = pd.date_range("2025-01-01", periods=10, freq="1D", tz="UTC")
    c1 = list(zip(idx, [100, 102, 101, 104, 106, 105, 108, 110, 109, 112]))
    c2 = list(zip(idx, [100, 101, 103, 102, 105, 107, 106, 109, 111, 110]))
    c3 = list(zip(idx, [100, 99, 102, 100, 103, 101, 104, 103, 106, 108]))

    corr = compute_daily_correlation_matrix({"S1": c1, "S2": c2, "S3": c3})
    assert corr.shape == (3, 3)
    assert np.allclose(np.diag(corr.values), 1.0)
    assert np.allclose(corr.values, corr.values.T)
