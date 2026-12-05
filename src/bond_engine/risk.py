"""Analytical and bump-and-reprice bond risk sensitivities (Duration, Convexity, DV01, KRD)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from bond_engine.conventions import DEFAULT_CALENDARS, CalendarRegistry
from bond_engine.curves import YieldCurve
from bond_engine.models import BondTermSheet, ValuationResult
from bond_engine.pricing import (
    BinomialOASPricer,
    ExactBondPricer,
    _compute_period_exponents_decimal,
)
from bond_engine.schedule import compute_accrued_interest, generate_cash_flows


DEFAULT_KRD_TENORS: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)


def analytical_duration_convexity(
    term_sheet: BondTermSheet,
    settlement_date: date,
    ytm: float,
    *,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
    floating_index_rates: dict[date, Decimal] | None = None,
) -> dict[str, float]:
    """Compute exact Macaulay duration, Modified duration, Convexity, and DV01 from YTM."""
    pricer = ExactBondPricer(calendar_registry=calendar_registry)
    future_cfs = pricer.future_cash_flows(term_sheet, settlement_date, floating_index_rates)
    if not future_cfs:
        return {
            "dirty_price": 0.0,
            "macaulay_duration": 0.0,
            "modified_duration": 0.0,
            "convexity": 0.0,
            "dv01": 0.0,
        }

    m = float(term_sheet.effective_compounding_frequency)
    base = 1.0 + ytm / m
    exponents = np.array(
        [float(e) for e in _compute_period_exponents_decimal(term_sheet, settlement_date, future_cfs)],
        dtype=np.float64,
    )
    times_years = exponents / m
    amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)
    pvs = amounts * (base ** (-exponents))
    dirty = float(np.sum(pvs))

    if dirty <= 0.0:
        return {
            "dirty_price": dirty,
            "macaulay_duration": 0.0,
            "modified_duration": 0.0,
            "convexity": 0.0,
            "dv01": 0.0,
        }

    mac_dur = float(np.sum(times_years * pvs) / dirty)
    mod_dur = mac_dur / base
    convexity = float(np.sum(times_years * (times_years + 1.0 / m) * pvs) / (dirty * base * base))

    # Exact central-difference DV01 (per 1 bp = 0.0001 yield shift)
    dy = 1e-4
    p_up = float(np.sum(amounts * ((1.0 + (ytm + dy) / m) ** (-exponents))))
    p_dn = float(np.sum(amounts * ((1.0 + (ytm - dy) / m) ** (-exponents))))
    dv01 = (p_dn - p_up) / 2.0

    return {
        "dirty_price": dirty,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }


def effective_duration_convexity(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    bump_bps: float = 1.0,
    oas_pricer: BinomialOASPricer | None = None,
    oas: float = 0.0,
    z_spread: float = 0.0,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
) -> tuple[float, float, float]:
    """Compute effective duration, effective convexity, and curve DV01 via parallel curve shifts."""
    exact = ExactBondPricer(calendar_registry=calendar_registry)
    curve_up = curve.shift(+bump_bps)
    curve_dn = curve.shift(-bump_bps)

    if term_sheet.call_put_schedule and oas_pricer is not None:
        p0 = oas_pricer.price_with_oas(term_sheet, settlement_date, curve, oas=oas)
        p_up = oas_pricer.price_with_oas(term_sheet, settlement_date, curve_up, oas=oas)
        p_dn = oas_pricer.price_with_oas(term_sheet, settlement_date, curve_dn, oas=oas)
    else:
        p0 = float(exact.dirty_price_from_curve(term_sheet, settlement_date, curve, z_spread=z_spread))
        p_up = float(exact.dirty_price_from_curve(term_sheet, settlement_date, curve_up, z_spread=z_spread))
        p_dn = float(exact.dirty_price_from_curve(term_sheet, settlement_date, curve_dn, z_spread=z_spread))

    if p0 <= 0.0:
        return 0.0, 0.0, 0.0

    dy = bump_bps * 1e-4
    eff_dur = (p_dn - p_up) / (2.0 * p0 * dy)
    eff_conv = (p_dn - 2.0 * p0 + p_up) / (p0 * dy * dy)
    dv01 = (p_dn - p_up) / (2.0 * bump_bps)
    return eff_dur, eff_conv, dv01


def key_rate_durations(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    key_tenors: Sequence[float] = DEFAULT_KRD_TENORS,
    bump_bps: float = 1.0,
    oas_pricer: BinomialOASPricer | None = None,
    oas: float = 0.0,
    z_spread: float = 0.0,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
) -> dict[float, float]:
    """Compute partial Key-Rate Durations across standard tenor buckets."""
    exact = ExactBondPricer(calendar_registry=calendar_registry)
    sorted_tenors = tuple(sorted(float(k) for k in key_tenors))

    if term_sheet.call_put_schedule and oas_pricer is not None:
        p0 = oas_pricer.price_with_oas(term_sheet, settlement_date, curve, oas=oas)
    else:
        p0 = float(exact.dirty_price_from_curve(term_sheet, settlement_date, curve, z_spread=z_spread))

    if p0 <= 0.0:
        return {k: 0.0 for k in sorted_tenors}

    dy = bump_bps * 1e-4
    krds: dict[float, float] = {}
    for k in sorted_tenors:
        c_up = curve.key_rate_shift(k, +bump_bps, sorted_tenors)
        c_dn = curve.key_rate_shift(k, -bump_bps, sorted_tenors)
        if term_sheet.call_put_schedule and oas_pricer is not None:
            p_up = oas_pricer.price_with_oas(term_sheet, settlement_date, c_up, oas=oas)
            p_dn = oas_pricer.price_with_oas(term_sheet, settlement_date, c_dn, oas=oas)
        else:
            p_up = float(exact.dirty_price_from_curve(term_sheet, settlement_date, c_up, z_spread=z_spread))
            p_dn = float(exact.dirty_price_from_curve(term_sheet, settlement_date, c_dn, z_spread=z_spread))
        krds[k] = (p_dn - p_up) / (2.0 * p0 * dy)

    return krds


def value_bond(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    *,
    market_clean_price: float | Decimal | None = None,
    z_spread: float = 0.0,
    calendar_registry: CalendarRegistry = DEFAULT_CALENDARS,
    floating_index_rates: dict[date, Decimal] | None = None,
    oas_pricer: BinomialOASPricer | None = None,
) -> ValuationResult:
    """Perform comprehensive single-bond valuation, yield/spread solving, and risk profiling."""
    exact = ExactBondPricer(calendar_registry=calendar_registry)
    schedule = generate_cash_flows(
        term_sheet,
        settlement_date=settlement_date,
        calendar_registry=calendar_registry,
        floating_index_rates=floating_index_rates,
    )
    ai = compute_accrued_interest(
        term_sheet, settlement_date, cash_flows=schedule, calendar_registry=calendar_registry
    )

    if market_clean_price is not None:
        clean = Decimal(str(market_clean_price))
        dirty = clean + ai
        solved_z = exact.solve_z_spread(
            term_sheet, settlement_date, clean, curve, floating_index_rates=floating_index_rates
        )
    else:
        clean, dirty, ai = exact.clean_price_from_curve(
            term_sheet,
            settlement_date,
            curve,
            z_spread=z_spread,
            floating_index_rates=floating_index_rates,
        )
        solved_z = z_spread

    ytm = exact.solve_ytm(
        term_sheet, settlement_date, clean, floating_index_rates=floating_index_rates
    )
    ytw: float | None = None
    oas_val: float | None = None

    if term_sheet.call_put_schedule:
        ytw, _ = exact.solve_ytw(term_sheet, settlement_date, clean)
        if oas_pricer is not None:
            oas_val = oas_pricer.solve_oas(term_sheet, settlement_date, clean, curve)

    ana = analytical_duration_convexity(
        term_sheet,
        settlement_date,
        ytm,
        calendar_registry=calendar_registry,
        floating_index_rates=floating_index_rates,
    )
    eff_dur, eff_conv, curve_dv01 = effective_duration_convexity(
        term_sheet,
        settlement_date,
        curve,
        bump_bps=1.0,
        oas_pricer=oas_pricer,
        oas=oas_val or 0.0,
        z_spread=solved_z,
        calendar_registry=calendar_registry,
    )
    krds = key_rate_durations(
        term_sheet,
        settlement_date,
        curve,
        bump_bps=1.0,
        oas_pricer=oas_pricer,
        oas=oas_val or 0.0,
        z_spread=solved_z,
        calendar_registry=calendar_registry,
    )

    return ValuationResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=ai,
        ytm=ytm,
        ytw=ytw,
        z_spread=solved_z,
        oas=oas_val,
        macaulay_duration=ana["macaulay_duration"],
        modified_duration=ana["modified_duration"],
        effective_duration=eff_dur,
        convexity=eff_conv if term_sheet.call_put_schedule else ana["convexity"],
        dv01=curve_dv01 if term_sheet.call_put_schedule else ana["dv01"],
        key_rate_durations=krds,
    )
