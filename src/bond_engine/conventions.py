"""High-precision day-count fractions, business-day rules, and holiday calendars."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal, getcontext

from bond_engine.models import BusinessDayConvention, DayCountConvention

# Ensure 50-digit internal precision so final Decimal outputs rounded to 12+ places are exact
getcontext().prec = 50


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian calendar year is a leap year."""
    return calendar.isleap(year)


def last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day of the given year and month."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d falls on the final calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def add_months(d: date, months: int, eom_rule: bool = True, anchor_eom: bool = False) -> date:
    """Shift a date by an integer number of months, preserving EOM when applicable."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = last_day_of_month(target_year, target_month)
    if eom_rule and (anchor_eom or is_end_of_month(d)):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


class HolidayCalendar:
    """Pluggable business-day calendar supporting weekends and custom holidays."""

    def __init__(self, name: str = "NONE", holidays: set[date] | frozenset[date] | None = None) -> None:
        self.name = name
        self.holidays: frozenset[date] = frozenset(holidays or ())

    def is_weekend(self, d: date) -> bool:
        return d.weekday() >= 5  # Saturday=5, Sunday=6

    def is_business_day(self, d: date) -> bool:
        if self.name == "NONE":
            return True
        return not self.is_weekend(d) and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a date according to the specified business-day convention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.name == "NONE":
            return d

        if self.is_business_day(d):
            return d

        if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_FOLLOWING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_PRECEDING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported business day convention: {convention}")


class CalendarRegistry:
    """Registry of standard market calendars plus dynamic user-registered calendars."""

    _BUILTIN_HOLIDAYS: dict[str, frozenset[date]] = {
        "NONE": frozenset(),
        "WEEKENDS": frozenset(),
        # Representative fixed Indian / TARGET / US market holidays across 2024-2030
        "IN_FIMMDA": frozenset(
            {
                date(y, 1, 26) for y in range(2020, 2036)
            }
            | {date(y, 8, 15) for y in range(2020, 2036)}
            | {date(y, 10, 2) for y in range(2020, 2036)}
            | {date(y, 12, 25) for y in range(2020, 2036)}
        ),
        "TARGET": frozenset(
            {date(y, 1, 1) for y in range(2020, 2036)}
            | {date(y, 5, 1) for y in range(2020, 2036)}
            | {date(y, 12, 25) for y in range(2020, 2036)}
            | {date(y, 12, 26) for y in range(2020, 2036)}
        ),
        "US_SIFMA": frozenset(
            {date(y, 1, 1) for y in range(2020, 2036)}
            | {date(y, 7, 4) for y in range(2020, 2036)}
            | {date(y, 12, 25) for y in range(2020, 2036)}
        ),
    }

    def __init__(self) -> None:
        self._calendars: dict[str, HolidayCalendar] = {
            name: HolidayCalendar(name=name, holidays=hols)
            for name, hols in self._BUILTIN_HOLIDAYS.items()
        }

    def register(self, cal: HolidayCalendar) -> None:
        self._calendars[cal.name] = cal

    def get(self, name: str) -> HolidayCalendar:
        if name not in self._calendars:
            raise KeyError(f"Unknown calendar '{name}'. Available: {sorted(self._calendars)}")
        return self._calendars[name]


DEFAULT_CALENDARS = CalendarRegistry()


def _act_act_isda(start: date, end: date) -> Decimal:
    """Compute ACT/ACT (ISDA) year fraction splitting across leap/non-leap years."""
    if start.year == end.year:
        denom = Decimal("366") if is_leap_year(start.year) else Decimal("365")
        return Decimal((end - start).days) / denom

    total = Decimal("0")
    # First partial year
    year_end = date(start.year + 1, 1, 1)
    denom_first = Decimal("366") if is_leap_year(start.year) else Decimal("365")
    total += Decimal((year_end - start).days) / denom_first

    # Full intermediate years add exactly 1.0 each
    full_years = end.year - start.year - 1
    if full_years > 0:
        total += Decimal(full_years)

    # Final partial year
    year_start = date(end.year, 1, 1)
    denom_last = Decimal("366") if is_leap_year(end.year) else Decimal("365")
    total += Decimal((end - year_start).days) / denom_last
    return total


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int,
) -> Decimal:
    """Compute ACT/ACT (ICMA Rule 251) period-aware year fraction."""
    if frequency <= 0:
        return _act_act_isda(start, end)

    if ref_start is None or ref_end is None:
        # Construct notional regular reference period anchored at end
        months = 12 // frequency
        notional_start = add_months(end, -months, eom_rule=True)
        if start >= notional_start:
            period_days = (end - notional_start).days
            return Decimal((end - start).days) / Decimal(frequency * period_days)
        return _act_act_isda(start, end)

    if ref_end <= ref_start:
        raise ValueError("ref_end must be strictly after ref_start for ACT/ACT_ICMA")

    if start >= ref_start and end <= ref_end:
        period_days = (ref_end - ref_start).days
        return Decimal((end - start).days) / Decimal(frequency * period_days)

    # Long stub / multi-period split using notional periods of 12/frequency months
    months = 12 // frequency
    anchor_eom = is_end_of_month(ref_end)
    total = Decimal("0")
    cur_end = ref_end
    while cur_end > start:
        cur_start = add_months(cur_end, -months, eom_rule=True, anchor_eom=anchor_eom)
        seg_start = max(start, cur_start)
        seg_end = min(end, cur_end)
        if seg_end > seg_start:
            period_days = (cur_end - cur_start).days
            total += Decimal((seg_end - seg_start).days) / Decimal(frequency * period_days)
        cur_end = cur_start
    return total


def _thirty_360_us(start: date, end: date) -> Decimal:
    """Compute 30/360 US (Bond Basis) day-count fraction."""
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    feb_last_1 = m1 == 2 and is_end_of_month(start)
    feb_last_2 = m2 == 2 and is_end_of_month(end)

    if feb_last_1 and feb_last_2:
        d2 = 30
    if feb_last_1:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30

    days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(days) / Decimal("360")


def _thirty_e_360(start: date, end: date) -> Decimal:
    """Compute 30E/360 (Eurobond Basis) day-count fraction."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / Decimal("360")


def _thirty_e_360_isda(start: date, end: date, is_maturity: bool = False) -> Decimal:
    """Compute 30E/360 (ISDA) day-count fraction."""
    d1 = start.day
    d2 = end.day
    if d1 == 31 or (start.month == 2 and is_end_of_month(start)):
        d1 = 30
    if d2 == 31 or (not is_maturity and end.month == 2 and is_end_of_month(end)):
        d2 = 30
    days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(days) / Decimal("360")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
    is_maturity: bool = False,
) -> Decimal:
    """Compute the exact Decimal year fraction between start and end under the given convention."""
    if end == start:
        return Decimal("0")
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            is_maturity=is_maturity,
        )

    if convention == DayCountConvention.ACT_360:
        return Decimal((end - start).days) / Decimal("360")
    if convention == DayCountConvention.ACT_365F:
        return Decimal((end - start).days) / Decimal("365")
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start, ref_end, frequency)
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start, end)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)
    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(start, end, is_maturity=is_maturity)

    raise ValueError(f"Unsupported day-count convention: {convention}")
