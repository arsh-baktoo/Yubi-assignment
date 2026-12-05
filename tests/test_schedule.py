"""Tests for cash-flow schedules: stubs, step-ups, amortization, FRNs, and ex-dividend rules."""

from datetime import date
from decimal import Decimal

from bond_engine.models import (
    AmortizationEntry,
    BondTermSheet,
    CouponStep,
    DayCountConvention,
    Frequency,
    StubType,
)
from bond_engine.schedule import compute_accrued_interest, generate_cash_flows


def test_short_and_long_first_stubs() -> None:
    # Maturity 2028-06-30, Semi-Annual, Issue 2025-04-15 -> regular dates backward: 25-06-30, 25-12-31...
    short_stub_bond = BondTermSheet(
        bond_id="STUB-SHORT",
        issue_date=date(2025, 4, 15),
        maturity_date=date(2028, 6, 30),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.SHORT_FIRST,
    )
    cfs_short = generate_cash_flows(short_stub_bond)
    assert cfs_short[0].accrual_end == date(2025, 6, 30)
    assert cfs_short[0].is_stub is True
    assert len(cfs_short) == 7

    long_stub_bond = BondTermSheet(
        bond_id="STUB-LONG",
        issue_date=date(2025, 4, 15),
        maturity_date=date(2028, 6, 30),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.SEMI_ANNUAL,
        stub_type=StubType.LONG_FIRST,
    )
    cfs_long = generate_cash_flows(long_stub_bond)
    assert cfs_long[0].accrual_end == date(2025, 12, 31)
    assert cfs_long[0].is_stub is True
    assert len(cfs_long) == 6


def test_step_up_and_amortizing_conservation_of_principal() -> None:
    bond = BondTermSheet(
        bond_id="STEP-AMORT",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        step_schedule=(CouponStep(date(2027, 1, 15), Decimal("0.08")),),
        amortization_schedule=(
            AmortizationEntry(date(2026, 1, 15), Decimal("0.30")),
            AmortizationEntry(date(2027, 1, 15), Decimal("0.30")),
        ),
    )
    cfs = generate_cash_flows(bond)
    assert len(cfs) == 3
    assert cfs[0].coupon_rate == Decimal("0.06")
    assert cfs[0].principal_amount == Decimal("300")
    assert cfs[1].remaining_notional == Decimal("700")
    assert cfs[2].coupon_rate == Decimal("0.08")
    assert cfs[2].remaining_notional == Decimal("400")
    assert cfs[2].principal_amount == Decimal("400")
    total_principal = sum((cf.principal_amount for cf in cfs), Decimal("0"))
    assert total_principal == Decimal("1000")


def test_frn_cap_and_floor_clipping() -> None:
    bond = BondTermSheet(
        bond_id="FRN-BOUNDED",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2026, 1, 15),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_360,
        floating_spread=Decimal("0.015"),
        floor_rate=Decimal("0.06"),
        cap_rate=Decimal("0.09"),
    )
    fixings = {
        date(2025, 1, 15): Decimal("0.03"),  # 0.03 + 0.015 = 0.045 -> clipped to floor 0.06
        date(2025, 7, 15): Decimal("0.09"),  # 0.09 + 0.015 = 0.105 -> clipped to cap 0.09
    }
    cfs = generate_cash_flows(bond, floating_index_rates=fixings)
    assert cfs[0].coupon_rate == Decimal("0.06")
    assert cfs[1].coupon_rate == Decimal("0.09")


def test_ex_dividend_negative_accrued_interest() -> None:
    bond = BondTermSheet(
        bond_id="EXDIV-BOND",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        ex_dividend_days=7,
    )
    # 3 days before 2026-07-15 coupon date -> strictly inside 7-day ex-div window
    settle_ex = date(2026, 7, 12)
    cfs = generate_cash_flows(bond, settlement_date=settle_ex)
    ai = compute_accrued_interest(bond, settle_ex, cash_flows=cfs)
    assert ai < Decimal("0")
    assert any(cf.is_ex_dividend for cf in cfs)
