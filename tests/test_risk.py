"""Tests for analytical vs numerical duration/convexity parity and KRD partition of unity."""

from datetime import date
from decimal import Decimal

from bond_engine.curves import MarketQuote, bootstrap_curve
from bond_engine.models import BondTermSheet, DayCountConvention, Frequency
from bond_engine.pricing import ExactBondPricer
from bond_engine.risk import (
    DEFAULT_KRD_TENORS,
    analytical_duration_convexity,
    effective_duration_convexity,
    key_rate_durations,
)


def test_zero_coupon_macaulay_duration_equals_maturity() -> None:
    ref = date(2026, 6, 15)
    zcb = BondTermSheet(
        bond_id="ZCB-5Y",
        issue_date=date(2021, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
    )
    ana = analytical_duration_convexity(zcb, ref, ytm=0.07)
    # 5 years + 1 leap day (2028) = 1826 / 365
    expected_years = (date(2031, 6, 15) - ref).days / 365.0
    assert abs(ana["macaulay_duration"] - expected_years) < 1e-6


def test_analytical_duration_convexity_matches_finite_difference() -> None:
    ref = date(2026, 6, 15)
    bond = BondTermSheet(
        bond_id="DUR-TEST",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2032, 6, 15),
        coupon_rate=Decimal("0.075"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    ytm = 0.068
    ana = analytical_duration_convexity(bond, ref, ytm)
    exact = ExactBondPricer()
    dy = 1e-4
    p0 = float(exact.dirty_price_from_yield(bond, ref, ytm))
    p_up = float(exact.dirty_price_from_yield(bond, ref, ytm + dy))
    p_dn = float(exact.dirty_price_from_yield(bond, ref, ytm - dy))

    fd_mod_dur = (p_dn - p_up) / (2.0 * p0 * dy)
    fd_conv = (p_dn - 2.0 * p0 + p_up) / (p0 * dy * dy)
    assert abs(ana["modified_duration"] - fd_mod_dur) < 1e-5
    assert abs(ana["convexity"] - fd_conv) < 1e-2
    assert ana["dv01"] > 0.0


def test_krd_partition_of_unity_equals_effective_duration() -> None:
    ref = date(2026, 6, 15)
    curve = bootstrap_curve(
        ref,
        [
            MarketQuote(0.5, "ZERO", 0.055),
            MarketQuote(2.0, "ZERO", 0.060),
            MarketQuote(5.0, "ZERO", 0.065),
            MarketQuote(10.0, "ZERO", 0.070),
            MarketQuote(20.0, "ZERO", 0.072),
        ],
    )
    bond = BondTermSheet(
        bond_id="KRD-TEST",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2034, 6, 15),
        coupon_rate=Decimal("0.07"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    eff_dur, _, _ = effective_duration_convexity(bond, ref, curve, bump_bps=1.0)
    krds = key_rate_durations(bond, ref, curve, key_tenors=DEFAULT_KRD_TENORS, bump_bps=1.0)
    assert abs(sum(krds.values()) - eff_dur) < 1e-3
    assert all(v >= -1e-6 for v in krds.values())
