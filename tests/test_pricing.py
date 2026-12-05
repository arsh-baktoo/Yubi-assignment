"""Tests for Exact Decimal pricer, Vectorized NumPy batch parity, YTM/Z-spread, and Callable OAS."""

from datetime import date
from decimal import Decimal

import numpy as np

from bond_engine.curves import MarketQuote, bootstrap_curve
from bond_engine.models import (
    BondTermSheet,
    CallPutScheduleEntry,
    DayCountConvention,
    Frequency,
    OptionType,
)
from bond_engine.pricing import BinomialOASPricer, ExactBondPricer, VectorizedBatchPricer


def test_par_bond_prices_at_100_on_coupon_date() -> None:
    bond = BondTermSheet(
        bond_id="PAR-TEST",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2030, 6, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.07"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    pricer = ExactBondPricer()
    clean, dirty, ai = pricer.clean_price_from_yield(bond, date(2026, 6, 15), Decimal("0.07"))
    assert ai == Decimal("0")
    assert abs(clean - Decimal("100")) < Decimal("1e-10")
    assert abs(dirty - Decimal("100")) < Decimal("1e-10")


def test_ytm_and_z_spread_roundtrip() -> None:
    ref = date(2026, 6, 15)
    bond = BondTermSheet(
        bond_id="RT-TEST",
        issue_date=date(2024, 3, 1),
        maturity_date=date(2031, 3, 1),
        coupon_rate=Decimal("0.065"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    pricer = ExactBondPricer()
    target_y = 0.08125
    clean, dirty, ai = pricer.clean_price_from_yield(bond, ref, target_y)
    assert abs((dirty - ai) - clean) < Decimal("1e-12")
    solved_y = pricer.solve_ytm(bond, ref, clean)
    assert abs(solved_y - target_y) < 1e-10

    curve = bootstrap_curve(
        ref,
        [MarketQuote(1.0, "ZERO", 0.055), MarketQuote(5.0, "ZERO", 0.060), MarketQuote(10.0, "ZERO", 0.064)],
    )
    clean_c, _, _ = pricer.clean_price_from_curve(bond, ref, curve, z_spread=0.0125)
    solved_z = pricer.solve_z_spread(bond, ref, clean_c, curve)
    assert abs(solved_z - 0.0125) < 1e-10


def test_callable_and_putable_option_bounds_and_ytw() -> None:
    ref = date(2026, 6, 15)
    curve = bootstrap_curve(
        ref,
        [MarketQuote(1.0, "ZERO", 0.05), MarketQuote(5.0, "ZERO", 0.055), MarketQuote(10.0, "ZERO", 0.06)],
    )
    straight = BondTermSheet(
        bond_id="STRAIGHT",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    callable_b = BondTermSheet(
        bond_id="CALLABLE",
        issue_date=straight.issue_date,
        maturity_date=straight.maturity_date,
        coupon_rate=straight.coupon_rate,
        frequency=straight.frequency,
        day_count=straight.day_count,
        call_put_schedule=(
            CallPutScheduleEntry(date(2028, 6, 15), Decimal("100.00"), OptionType.CALL),
        ),
    )
    putable_b = BondTermSheet(
        bond_id="PUTABLE",
        issue_date=straight.issue_date,
        maturity_date=straight.maturity_date,
        coupon_rate=straight.coupon_rate,
        frequency=straight.frequency,
        day_count=straight.day_count,
        call_put_schedule=(
            CallPutScheduleEntry(date(2028, 6, 15), Decimal("100.00"), OptionType.PUT),
        ),
    )

    oas_pricer = BinomialOASPricer(steps_per_year=12, volatility=0.012)
    p_straight = oas_pricer.price_with_oas(straight, ref, curve, oas=0.0)
    p_call = oas_pricer.price_with_oas(callable_b, ref, curve, oas=0.0)
    p_put = oas_pricer.price_with_oas(putable_b, ref, curve, oas=0.0)
    assert p_call <= p_straight + 1e-9
    assert p_straight <= p_put + 1e-9

    # Premium callable bond must have YTW <= YTM
    exact = ExactBondPricer()
    ytm = exact.solve_ytm(callable_b, ref, Decimal("106.50"))
    ytw, ex_yields = exact.solve_ytw(callable_b, ref, Decimal("106.50"))
    assert len(ex_yields) == 1
    assert ytw <= ytm


def test_vectorized_batch_parity_with_exact_decimal() -> None:
    ref = date(2026, 6, 15)
    bonds = [
        BondTermSheet(
            bond_id=f"B{i}",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2027 + i, 7, 15),
            coupon_rate=Decimal(f"0.0{4 + i}"),
            frequency=Frequency.SEMI_ANNUAL if i % 2 == 0 else Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F if i % 2 == 0 else DayCountConvention.THIRTY_360_US,
        )
        for i in range(6)
    ]
    yields = np.array([0.045, 0.062, 0.075, 0.088, 0.051, 0.095], dtype=np.float64)

    exact = ExactBondPricer()
    vec = VectorizedBatchPricer()
    packed = vec.pack_portfolio(bonds, ref)
    clean_vec, dirty_vec = vec.price_packed_from_yields(packed, yields)

    for i, (b, y) in enumerate(zip(bonds, yields)):
        c_ex, d_ex, _ = exact.clean_price_from_yield(b, ref, float(y))
        assert abs(clean_vec[i] - float(c_ex)) < 1e-11
        assert abs(dirty_vec[i] - float(d_ex)) < 1e-11

    solved = vec.solve_ytm_batch(packed, clean_vec)
    assert np.max(np.abs(solved - yields)) < 1e-9
