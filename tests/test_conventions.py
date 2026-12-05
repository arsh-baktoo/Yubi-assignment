"""Unit and edge-case tests for day-count fractions, EOM rules, and business-day calendars."""

from datetime import date
from decimal import Decimal

from bond_engine.conventions import (
    DEFAULT_CALENDARS,
    HolidayCalendar,
    add_months,
    year_fraction,
)
from bond_engine.models import BusinessDayConvention, DayCountConvention


def test_act_360_and_act_365f() -> None:
    d1, d2 = date(2025, 1, 15), date(2025, 7, 15)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal("181") / Decimal("360")
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal("181") / Decimal("365")


def test_act_act_isda_leap_boundary() -> None:
    d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
    expected = Decimal("184") / Decimal("366") + Decimal("181") / Decimal("365")
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == expected


def test_act_act_icma_regular_and_long_stub() -> None:
    d1, d2 = date(2025, 2, 15), date(2025, 8, 15)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    ) == Decimal("0.5")

    mid = date(2025, 5, 16)
    frac = year_fraction(
        d1, mid, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    )
    assert frac == Decimal("90") / Decimal(2 * 181)

    stub_start = date(2024, 11, 15)
    first_cpn = date(2025, 8, 15)
    long_frac = year_fraction(
        stub_start,
        first_cpn,
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2025, 2, 15),
        ref_end=first_cpn,
        frequency=2,
    )
    assert Decimal("0.74") < long_frac < Decimal("0.76")


def test_thirty_360_variants_february_and_31st_edges() -> None:
    d1, d2 = date(2025, 2, 28), date(2025, 3, 31)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == Decimal("30") / Decimal("360")
    assert year_fraction(
        date(2025, 2, 15), date(2025, 3, 31), DayCountConvention.THIRTY_360_US
    ) == Decimal("46") / Decimal("360")

    assert year_fraction(
        date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US
    ) == Decimal("1")

    assert year_fraction(
        date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal("60") / Decimal("360")

    assert year_fraction(
        date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_E_360_ISDA, is_maturity=False
    ) == Decimal("30") / Decimal("360")
    assert year_fraction(
        date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_E_360_ISDA, is_maturity=True
    ) == Decimal("30") / Decimal("360")


def test_business_day_modified_following_month_boundary() -> None:
    sat = date(2026, 1, 31)
    cal = HolidayCalendar("WEEKENDS")
    assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)

    aug1 = date(2026, 8, 1)
    fimmda = DEFAULT_CALENDARS.get("IN_FIMMDA")
    assert fimmda.adjust(aug1, BusinessDayConvention.PRECEDING) == date(2026, 7, 31)
    assert fimmda.adjust(aug1, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 8, 3)


def test_add_months_eom_preservation() -> None:
    assert add_months(date(2024, 2, 29), 6, eom_rule=True) == date(2024, 8, 31)
    assert add_months(date(2024, 8, 31), -6, eom_rule=True) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12, eom_rule=False) == date(2025, 2, 28)
