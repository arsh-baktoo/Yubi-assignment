"""Deterministic cash-flow schedule generator supporting stubs, step-ups, amortization, FRNs, and ex-dividend rules."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from bond_engine.conventions import (
    DEFAULT_CALENDARS,
    CalendarRegistry,
    HolidayCalendar,
    add_months,
    is_end_of_month,
    year_fraction,
)
from bond_engine.models import (
    BondTermSheet,
    CashFlow,
    Frequency,
    StubType,
)


def _generate_unadjusted_dates(term_sheet: BondTermSheet) -> list[tuple[date, bool]]:
    """Generate ordered (accrual_boundary, is_stub_end) dates from issue_date to maturity_date."""
    issue = term_sheet.issue_date
    maturity = term_sheet.maturity_date

    if term_sheet.frequency == Frequency.ZERO:
        return [(issue, False), (maturity, False)]

    months = 12 // term_sheet.frequency.value

    # Handle explicit front/back stub anchor dates if supplied
    if term_sheet.first_coupon_date is not None and term_sheet.penultimate_coupon_date is not None:
        dates: list[tuple[date, bool]] = [(issue, False)]
        first_c = term_sheet.first_coupon_date
        penult_c = term_sheet.penultimate_coupon_date
        anchor_eom = term_sheet.eom_rule and is_end_of_month(first_c)
        dates.append((first_c, True))
        cur = first_c
        while cur < penult_c:
            nxt = add_months(cur, months, eom_rule=term_sheet.eom_rule, anchor_eom=anchor_eom)
            if nxt >= penult_c:
                break
            dates.append((nxt, False))
            cur = nxt
        if penult_c > first_c:
            dates.append((penult_c, False))
        if maturity > penult_c:
            dates.append((maturity, True))
        return dates

    if term_sheet.first_coupon_date is not None:
        first_c = term_sheet.first_coupon_date
        anchor_eom = term_sheet.eom_rule and is_end_of_month(first_c)
        dates = [(issue, False), (first_c, True)]
        cur = first_c
        while cur < maturity:
            nxt = add_months(cur, months, eom_rule=term_sheet.eom_rule, anchor_eom=anchor_eom)
            if nxt >= maturity:
                is_last_stub = nxt > maturity
                dates.append((maturity, is_last_stub))
                break
            dates.append((nxt, False))
            cur = nxt
        return dates

    if term_sheet.penultimate_coupon_date is not None:
        penult_c = term_sheet.penultimate_coupon_date
        anchor_eom = term_sheet.eom_rule and is_end_of_month(penult_c)
        rev: list[tuple[date, bool]] = [(maturity, True), (penult_c, False)]
        cur = penult_c
        while cur > issue:
            prv = add_months(cur, -months, eom_rule=term_sheet.eom_rule, anchor_eom=anchor_eom)
            if prv <= issue:
                rev.append((issue, False))
                break
            rev.append((prv, False))
            cur = prv
        rev.reverse()
        return rev

    # Standard backward/forward schedule generation based on StubType
    if term_sheet.stub_type in (StubType.NONE, StubType.SHORT_FIRST, StubType.LONG_FIRST):
        anchor_eom = term_sheet.eom_rule and is_end_of_month(maturity)
        rev_dates: list[date] = [maturity]
        cur = maturity
        while True:
            prv = add_months(cur, -months, eom_rule=term_sheet.eom_rule, anchor_eom=anchor_eom)
            if prv <= issue:
                break
            rev_dates.append(prv)
            cur = prv

        if cur == issue:
            rev_dates.append(issue)
            ordered = list(reversed(rev_dates))
            return [(d, False) for d in ordered]

        # Regular grid does not hit issue_date exactly
        if term_sheet.stub_type == StubType.LONG_FIRST and len(rev_dates) >= 2:
            # Merge the first partial stub into the following full period
            rev_dates.pop()
            rev_dates.append(issue)
            ordered = list(reversed(rev_dates))
            return [(ordered[0], False), (ordered[1], True)] + [(d, False) for d in ordered[2:]]

        rev_dates.append(issue)
        ordered = list(reversed(rev_dates))
        return [(ordered[0], False), (ordered[1], True)] + [(d, False) for d in ordered[2:]]

    # Forward generation for SHORT_LAST / LONG_LAST
    anchor_eom = term_sheet.eom_rule and is_end_of_month(issue)
    fwd_dates: list[date] = [issue]
    cur = issue
    while True:
        nxt = add_months(cur, months, eom_rule=term_sheet.eom_rule, anchor_eom=anchor_eom)
        if nxt >= maturity:
            break
        fwd_dates.append(nxt)
        cur = nxt

    if cur == maturity:
        return [(d, False) for d in fwd_dates]

    if term_sheet.stub_type == StubType.LONG_LAST and len(fwd_dates) >= 2:
        fwd_dates.pop()
    fwd_dates.append(maturity)
    return [(d, i == len(fwd_dates) - 1) for i, d in enumerate(fwd_dates)]


def _resolve_coupon_rate(
    term_sheet: BondTermSheet,
    accrual_start: date,
    floating_index_rates: dict[date, Decimal] | None = None,
) -> Decimal:
    """Resolve annualized coupon rate for an accrual period (fixed, step-up, or floating)."""
    if term_sheet.frequency == Frequency.ZERO:
        return Decimal("0")

    if term_sheet.floating_spread is not None:
        base_rate = term_sheet.coupon_rate
        if floating_index_rates:
            # Use latest known index fixing on or before accrual_start
            eligible = [d for d in floating_index_rates if d <= accrual_start]
            if eligible:
                base_rate = floating_index_rates[max(eligible)]
        rate = base_rate + term_sheet.floating_spread
        if term_sheet.floor_rate is not None:
            rate = max(rate, term_sheet.floor_rate)
        if term_sheet.cap_rate is not None:
            rate = min(rate, term_sheet.cap_rate)
        return rate

    if term_sheet.step_schedule:
        active_rate = term_sheet.coupon_rate
        for step in sorted(term_sheet.step_schedule, key=lambda s: s.effective_date):
            if step.effective_date <= accrual_start:
                active_rate = step.annual_rate
        return active_rate

    return term_sheet.coupon_rate


def generate_cash_flows(
    term_sheet: BondTermSheet,
    *,
    settlement_date: date | None = None,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
    floating_index_rates: dict[date, Decimal] | None = None,
) -> list[CashFlow]:
    """Generate the complete, deterministic cash-flow schedule for a BondTermSheet."""
    cal: HolidayCalendar = calendar_registry.get(term_sheet.calendar_name)
    boundaries = _generate_unadjusted_dates(term_sheet)
    freq_val = term_sheet.frequency.value

    # Map amortization schedule onto payment dates (or closest matching period end)
    amort_by_date: dict[date, Decimal] = {}
    for entry in term_sheet.amortization_schedule:
        amort_by_date[entry.payment_date] = (
            amort_by_date.get(entry.payment_date, Decimal("0")) + entry.principal_fraction
        )

    remaining_notional = term_sheet.face_value
    cash_flows: list[CashFlow] = []
    n_periods = len(boundaries) - 1

    for idx in range(n_periods):
        unadj_start, _ = boundaries[idx]
        unadj_end, is_stub = boundaries[idx + 1]
        is_final = idx == n_periods - 1

        pay_date = cal.adjust(unadj_end, term_sheet.business_day_convention)

        # Determine reference period for ACT/ACT_ICMA when stub is present
        ref_start: date | None = None
        ref_end: date | None = None
        if freq_val > 0:
            months = 12 // freq_val
            if is_stub and idx == 0:
                ref_end = unadj_end
                ref_start = add_months(unadj_end, -months, eom_rule=term_sheet.eom_rule)
            elif is_stub and is_final:
                ref_start = unadj_start
                ref_end = add_months(unadj_start, months, eom_rule=term_sheet.eom_rule)
            else:
                ref_start = unadj_start
                ref_end = unadj_end

        alpha = year_fraction(
            unadj_start,
            unadj_end,
            term_sheet.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=freq_val,
            is_maturity=is_final,
        )

        rate = _resolve_coupon_rate(term_sheet, unadj_start, floating_index_rates)
        coupon_amount = remaining_notional * rate * alpha

        # Principal repayment: explicit amortization or remaining notional at maturity
        amort_frac = amort_by_date.get(unadj_end, Decimal("0"))
        if amort_frac == Decimal("0") and pay_date != unadj_end:
            amort_frac = amort_by_date.get(pay_date, Decimal("0"))

        if is_final:
            principal_amount = remaining_notional
        else:
            principal_amount = min(remaining_notional, term_sheet.face_value * amort_frac)

        is_ex_div = False
        if settlement_date is not None and term_sheet.ex_dividend_days > 0:
            ex_cutoff = pay_date - timedelta(days=term_sheet.ex_dividend_days)
            if ex_cutoff <= settlement_date < pay_date:
                is_ex_div = True

        cash_flows.append(
            CashFlow(
                accrual_start=unadj_start,
                accrual_end=unadj_end,
                payment_date=pay_date,
                accrual_factor=alpha,
                coupon_rate=rate,
                coupon_amount=coupon_amount,
                principal_amount=principal_amount,
                remaining_notional=remaining_notional,
                is_stub=is_stub,
                is_ex_dividend=is_ex_div,
            )
        )
        remaining_notional -= principal_amount

    return cash_flows


def compute_accrued_interest(
    term_sheet: BondTermSheet,
    settlement_date: date,
    cash_flows: list[CashFlow] | None = None,
    *,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
) -> Decimal:
    """Compute exact accrued interest as of settlement_date (supports ex-dividend negative accrual)."""
    if term_sheet.frequency == Frequency.ZERO:
        return Decimal("0")
    if settlement_date <= term_sheet.issue_date or settlement_date >= term_sheet.maturity_date:
        return Decimal("0")

    schedule = cash_flows if cash_flows is not None else generate_cash_flows(
        term_sheet, settlement_date=settlement_date, calendar_registry=calendar_registry
    )

    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            freq_val = term_sheet.frequency.value
            months = 12 // freq_val
            if cf.is_stub and cf.accrual_start == term_sheet.issue_date:
                ref_end = cf.accrual_end
                ref_start = add_months(ref_end, -months, eom_rule=term_sheet.eom_rule)
            elif cf.is_stub and cf.accrual_end == term_sheet.maturity_date:
                ref_start = cf.accrual_start
                ref_end = add_months(ref_start, months, eom_rule=term_sheet.eom_rule)
            else:
                ref_start = cf.accrual_start
                ref_end = cf.accrual_end

            if cf.is_ex_dividend:
                # Ex-dividend: buyer foregoes next coupon, so AI is negative for remaining fraction
                rem_alpha = year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    term_sheet.day_count,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    frequency=freq_val,
                    is_maturity=False,
                )
                return -(cf.remaining_notional * cf.coupon_rate * rem_alpha)

            accrued_alpha = year_fraction(
                cf.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=freq_val,
                is_maturity=False,
            )
            return cf.remaining_notional * cf.coupon_rate * accrued_alpha

    return Decimal("0")
