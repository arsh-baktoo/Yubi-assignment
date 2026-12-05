"""Tests for yield curve bootstrapping, forward positivity, shocks, and NSS fitting."""

from datetime import date
import math

import numpy as np

from bond_engine.curves import MarketQuote, NelsonSiegelSvenssonModel, bootstrap_curve
from bond_engine.models import InterpolationMethod


def test_bootstrap_recovers_par_bonds_exactly() -> None:
    ref = date(2026, 6, 15)
    quotes = [
        MarketQuote(0.25, "TBILL", 0.050, compounding="SIMPLE"),
        MarketQuote(0.50, "TBILL", 0.052, compounding="SIMPLE"),
        MarketQuote(1.00, "PAR_BOND", 0.055, frequency=2),
        MarketQuote(2.00, "PAR_BOND", 0.058, frequency=2),
        MarketQuote(5.00, "PAR_BOND", 0.062, frequency=2),
        MarketQuote(10.0, "PAR_BOND", 0.065, frequency=2),
    ]
    curve = bootstrap_curve(ref, quotes, interpolation=InterpolationMethod.LOG_LINEAR_DF)

    # Verify T-bill discount factors
    assert abs(curve.discount_factor(0.25) - 1.0 / (1.0 + 0.050 * 0.25)) < 1e-12
    assert abs(curve.discount_factor(0.50) - 1.0 / (1.0 + 0.052 * 0.50)) < 1e-12

    # Verify every par bond prices back to 1.000000000000 on the bootstrapped curve
    for q in quotes:
        if q.quote_type == "PAR_BOND":
            n = round(q.tenor_years * q.frequency)
            dt = 1.0 / q.frequency
            pv = 0.0
            for k in range(1, n + 1):
                cf = q.rate * dt + (1.0 if k == n else 0.0)
                pv += cf * curve.discount_factor(k * dt)
            assert abs(pv - 1.0) < 1e-10

    # Verify positive forward rates across curve
    grid = np.linspace(0.1, 10.0, 50)
    for t1, t2 in zip(grid[:-1], grid[1:]):
        assert curve.forward_rate(float(t1), float(t2)) > 0.0


def test_parallel_and_key_rate_tent_shifts() -> None:
    ref = date(2026, 6, 15)
    quotes = [
        MarketQuote(1.0, "ZERO", 0.06),
        MarketQuote(5.0, "ZERO", 0.065),
        MarketQuote(10.0, "ZERO", 0.07),
    ]
    curve = bootstrap_curve(ref, quotes)
    shifted = curve.shift(25.0)
    assert abs((shifted.zero_rate(5.0) - curve.zero_rate(5.0)) - 0.0025) < 1e-12

    # Key-rate tent shifts across all keys must sum to parallel shift
    keys = (1.0, 5.0, 10.0)
    sum_delta_r = sum(curve.key_rate_shift(k, 10.0, keys).zero_rate(3.0) - curve.zero_rate(3.0) for k in keys)
    assert abs(sum_delta_r - 0.0010) < 1e-11


def test_nelson_siegel_svensson_roundtrip() -> None:
    ref = date(2026, 6, 15)
    true_nss = NelsonSiegelSvenssonModel(
        beta0=0.072, beta1=-0.015, beta2=0.012, beta3=0.005, tau1=1.4, tau2=4.5
    )
    tenors = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    zeros = [float(true_nss.zero_rate(t)) for t in tenors]
    fitted = NelsonSiegelSvenssonModel.fit(tenors, zeros)
    curve = fitted.to_yield_curve(ref, tenors=tenors)
    for t, y_true in zip(tenors, zeros):
        assert abs(curve.zero_rate(t) - y_true) < 1e-5
        assert math.isfinite(curve.discount_factor(t))
