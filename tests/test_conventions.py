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
    d1, d2 = date(2025, 1, 15), date(2025, 7, 15)  # 181 days
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal("181") / Decimal("360")
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal("181") / Decimal("365")


def test_act_act_isda_leap_boundary() -> None:
    # 2024 is a leap year (366 days), 2025 is non-leap (365 days)
    d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
    expected = Decimal("184") / Decimal("366") + Decimal("181") / Decimal("365")
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == expected


def test_act_act_icma_regular_and_long_stub() -> None:
    # Full semi-annual regular period -> exact 0.5 regardless of 181 vs 184 days
    d1, d2 = date(2025, 2, 15), date(2025, 8, 15)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    ) == Decimal("0.5")

    # Halfway accrued in 181-day period
    mid = date(2025, 5, 16)  # 90 days
    frac = year_fraction(
        d1, mid, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    )
    assert frac == Decimal("90") / Decimal(2 * 181)

    # Long stub spanning > 1 regular semi-annual period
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
    # 30/360 US (ISDA 4.16(f)): Feb 28 (EOM -> D1=30) to Mar 31 (D1>=30 -> D2=30) => 30/360
    d1, d2 = date(2025, 2, 28), date(2025, 3, 31)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == Decimal("30") / Decimal("360")
    # Feb 15 (D1=15 < 30) to Mar 31 (D2 stays 31) => 46/360
    assert year_fraction(
        date(2025, 2, 15), date(2025, 3, 31), DayCountConvention.THIRTY_360_US
    ) == Decimal("46") / Decimal("360")

    # 30/360 US: Feb 28 to Feb 28 next year (leap 2024 -> 2025)
    assert year_fraction(
        date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US
    ) == Decimal("1")

    # 30E/360: 31st always becomes 30th
    assert year_fraction(
        date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_E_360
    ) == Decimal("60") / Decimal("360")

    # 30E/360_ISDA: Feb end becomes 30 unless maturity
    assert year_fraction(
        date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_E_360_ISDA, is_maturity=False
    ) == Decimal("30") / Decimal("360")
    assert year_fraction(
        date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_E_360_ISDA, is_maturity=True
    ) == Decimal("30") / Decimal("360")


def test_business_day_modified_following_month_boundary() -> None:
    # 2026-01-31 is Saturday; FOLLOWING -> Feb 2 (Monday), MODIFIED_FOLLOWING -> Jan 30 (Friday)
    sat = date(2026, 1, 31)
    cal = HolidayCalendar("WEEKENDS")
    assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)

    # 2026-08-15 is Saturday and Indian Independence Day; 2026-08-01 is Saturday -> PRECEDING=Jul 31, MOD_PRECEDING=Aug 3
    aug1 = date(2026, 8, 1)
    fimmda = DEFAULT_CALENDARS.get("IN_FIMMDA")
    assert fimmda.adjust(aug1, BusinessDayConvention.PRECEDING) == date(2026, 7, 31)
    assert fimmda.adjust(aug1, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 8, 3)


def test_add_months_eom_preservation() -> None:
    assert add_months(date(2024, 2, 29), 6, eom_rule=True) == date(2024, 8, 31)
    assert add_months(date(2024, 8, 31), -6, eom_rule=True) == date(2024, 2, 29)
    assert add_months(date(2024, 2, 29), 12, eom_rule=False) == date(2025, 2, 28)
