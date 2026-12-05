"""Dual-precision bond pricing engine: Exact Decimal reference + Vectorized NumPy batch pricer."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import math
from typing import Sequence

import numpy as np
from scipy.optimize import brentq

from bond_engine.conventions import DEFAULT_CALENDARS, CalendarRegistry, year_fraction
from bond_engine.curves import YieldCurve
from bond_engine.models import (
    BondTermSheet,
    CashFlow,
    DayCountConvention,
    Frequency,
    OptionType,
)
from bond_engine.schedule import compute_accrued_interest, generate_cash_flows


def _compute_period_exponents_decimal(
    term_sheet: BondTermSheet,
    settlement_date: date,
    future_cfs: list[CashFlow],
) -> list[Decimal]:
    """Compute exact compounding exponents (number of compounding periods from settlement)."""
    comp_freq = term_sheet.effective_compounding_frequency
    freq_dec = Decimal(comp_freq)

    # Check if regular periodic schedule matches street convention cleanly
    exponents: list[Decimal] = []
    for idx, cf in enumerate(future_cfs):
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            # First active coupon period: fractional stub/accrual remaining
            if term_sheet.frequency != Frequency.ZERO and comp_freq == term_sheet.frequency.value:
                rem_alpha = year_fraction(
                    settlement_date,
                    cf.accrual_end,
                    term_sheet.day_count,
                    ref_start=cf.accrual_start,
                    ref_end=cf.accrual_end,
                    frequency=comp_freq,
                )
                exponents.append(rem_alpha * freq_dec)
            else:
                t_yr = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
                exponents.append(t_yr * freq_dec)
        else:
            if (
                exponents
                and term_sheet.frequency != Frequency.ZERO
                and comp_freq == term_sheet.frequency.value
                and not cf.is_stub
            ):
                exponents.append(exponents[-1] + Decimal("1"))
            else:
                t_yr = year_fraction(settlement_date, cf.payment_date, term_sheet.day_count)
                exponents.append(t_yr * freq_dec)
    return exponents


class ExactBondPricer:
    """Deterministic arbitrary-precision Decimal reference pricer."""

    def __init__(self, calendar_registry: CalendarRegistry = DEFAULT_CALENDARS) -> None:
        self.calendar_registry = calendar_registry

    def future_cash_flows(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        floating_index_rates: dict[date, Decimal] | None = None,
    ) -> list[CashFlow]:
        """Return strictly future cash flows received by buyer after settlement_date."""
        schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
            floating_index_rates=floating_index_rates,
        )
        out: list[CashFlow] = []
        for cf in schedule:
            if cf.payment_date <= settlement_date:
                continue
            if cf.is_ex_dividend:
                # Buyer receives principal (if any) but forfeits coupon
                if cf.principal_amount > Decimal("0"):
                    out.append(
                        CashFlow(
                            accrual_start=cf.accrual_start,
                            accrual_end=cf.accrual_end,
                            payment_date=cf.payment_date,
                            accrual_factor=cf.accrual_factor,
                            coupon_rate=Decimal("0"),
                            coupon_amount=Decimal("0"),
                            principal_amount=cf.principal_amount,
                            remaining_notional=cf.remaining_notional,
                            is_stub=cf.is_stub,
                            is_ex_dividend=True,
                        )
                    )
                continue
            out.append(cf)
        return out

    def dirty_price_from_yield(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        ytm: float | Decimal,
        floating_index_rates: dict[date, Decimal] | None = None,
    ) -> Decimal:
        """Compute exact Decimal dirty price given periodic annualized YTM."""
        if settlement_date >= term_sheet.maturity_date:
            return Decimal("0")

        future_cfs = self.future_cash_flows(term_sheet, settlement_date, floating_index_rates)
        if not future_cfs:
            return Decimal("0")

        y = Decimal(str(ytm)) if not isinstance(ytm, Decimal) else ytm
        comp_freq = Decimal(term_sheet.effective_compounding_frequency)
        base = Decimal("1") + (y / comp_freq)
        if base <= Decimal("0"):
            raise ValueError(f"Yield {ytm} produces non-positive compounding base {base}")

        ln_base = base.ln()
        exponents = _compute_period_exponents_decimal(term_sheet, settlement_date, future_cfs)
        pv = Decimal("0")
        for cf, exp in zip(future_cfs, exponents):
            df = (-exp * ln_base).exp()
            pv += cf.total_amount * df
        return pv

    def clean_price_from_yield(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        ytm: float | Decimal,
        floating_index_rates: dict[date, Decimal] | None = None,
    ) -> tuple[Decimal, Decimal, Decimal]:
        """Return (clean_price, dirty_price, accrued_interest) as exact Decimals."""
        schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
            floating_index_rates=floating_index_rates,
        )
        ai = compute_accrued_interest(
            term_sheet,
            settlement_date,
            cash_flows=schedule,
            calendar_registry=self.calendar_registry,
        )
        dirty = self.dirty_price_from_yield(
            term_sheet, settlement_date, ytm, floating_index_rates=floating_index_rates
        )
        clean = dirty - ai
        return clean, dirty, ai

    def dirty_price_from_curve(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        curve: YieldCurve,
        z_spread: float | Decimal = Decimal("0"),
        floating_index_rates: dict[date, Decimal] | None = None,
    ) -> Decimal:
        """Compute exact Decimal dirty price by discounting each cash flow along curve + z_spread."""
        if settlement_date >= term_sheet.maturity_date:
            return Decimal("0")

        future_cfs = self.future_cash_flows(term_sheet, settlement_date, floating_index_rates)
        if not future_cfs:
            return Decimal("0")

        z = Decimal(str(z_spread)) if not isinstance(z_spread, Decimal) else z_spread
        pv = Decimal("0")
        df_settle = curve.discount_factor_decimal(curve.time_from_date_decimal(settlement_date))
        t_settle = curve.time_from_date_decimal(settlement_date)

        for cf in future_cfs:
            t_pay = curve.time_from_date_decimal(cf.payment_date)
            dt_settle = t_pay - t_settle
            df_pay = curve.discount_factor_decimal(t_pay) / df_settle
            if z != Decimal("0"):
                df_pay *= (-z * dt_settle).exp()
            pv += cf.total_amount * df_pay
        return pv

    def clean_price_from_curve(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        curve: YieldCurve,
        z_spread: float | Decimal = Decimal("0"),
        floating_index_rates: dict[date, Decimal] | None = None,
    ) -> tuple[Decimal, Decimal, Decimal]:
        """Return (clean_price, dirty_price, accrued_interest) discounted on YieldCurve."""
        schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
            floating_index_rates=floating_index_rates,
        )
        ai = compute_accrued_interest(
            term_sheet,
            settlement_date,
            cash_flows=schedule,
            calendar_registry=self.calendar_registry,
        )
        dirty = self.dirty_price_from_curve(
            term_sheet,
            settlement_date,
            curve,
            z_spread=z_spread,
            floating_index_rates=floating_index_rates,
        )
        return dirty - ai, dirty, ai

    def solve_ytm(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        clean_price: float | Decimal,
        floating_index_rates: dict[date, Decimal] | None = None,
        tol: float = 1e-12,
    ) -> float:
        """Solve periodic annualized YTM from clean price via safeguarded Newton-Raphson + Brent."""
        schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
            floating_index_rates=floating_index_rates,
        )
        ai = compute_accrued_interest(
            term_sheet,
            settlement_date,
            cash_flows=schedule,
            calendar_registry=self.calendar_registry,
        )
        target_dirty = float(Decimal(str(clean_price)) + ai)
        if target_dirty <= 0.0:
            raise ValueError(f"Target dirty price must be positive, got {target_dirty}")

        future_cfs = self.future_cash_flows(term_sheet, settlement_date, floating_index_rates)
        if not future_cfs:
            return 0.0

        exponents = np.array(
            [float(e) for e in _compute_period_exponents_decimal(term_sheet, settlement_date, future_cfs)],
            dtype=np.float64,
        )
        amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)
        m = float(term_sheet.effective_compounding_frequency)

        # Safeguarded Newton-Raphson starting from coupon rate
        y = float(term_sheet.coupon_rate) if term_sheet.coupon_rate > 0 else 0.05
        lo, hi = -m + 1e-4, 5.0

        for _ in range(30):
            base = 1.0 + y / m
            if base <= 1e-9:
                break
            dfs = base ** (-exponents)
            pv = float(np.dot(amounts, dfs))
            diff = pv - target_dirty
            if abs(diff) < tol:
                return y
            dpv_dy = float(-np.dot(amounts, exponents * dfs) / (m * base))
            if abs(dpv_dy) < 1e-14:
                break
            y_next = y - diff / dpv_dy
            if not (lo < y_next < hi):
                break
            if abs(y_next - y) < tol:
                return y_next
            y = y_next

        # Guaranteed fallback via Brent's method
        def objective(rate: float) -> float:
            b = 1.0 + rate / m
            return float(np.dot(amounts, b ** (-exponents))) - target_dirty

        return float(brentq(objective, lo, hi, xtol=tol, maxiter=200))

    def solve_z_spread(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        clean_price: float | Decimal,
        curve: YieldCurve,
        floating_index_rates: dict[date, Decimal] | None = None,
        tol: float = 1e-12,
    ) -> float:
        """Solve constant continuous Z-spread over curve matching observed clean_price."""
        schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
            floating_index_rates=floating_index_rates,
        )
        ai = compute_accrued_interest(
            term_sheet,
            settlement_date,
            cash_flows=schedule,
            calendar_registry=self.calendar_registry,
        )
        target_dirty = float(Decimal(str(clean_price)) + ai)
        future_cfs = self.future_cash_flows(term_sheet, settlement_date, floating_index_rates)
        if not future_cfs:
            return 0.0

        t_settle = curve.time_from_date(settlement_date)
        df_settle = curve.discount_factor(t_settle)
        pay_times = np.array([curve.time_from_date(cf.payment_date) for cf in future_cfs], dtype=np.float64)
        dt_settle = pay_times - t_settle
        base_dfs = curve.discount_factors(pay_times) / df_settle
        amounts = np.array([float(cf.total_amount) for cf in future_cfs], dtype=np.float64)

        def objective(z: float) -> float:
            return float(np.dot(amounts, base_dfs * np.exp(-z * dt_settle))) - target_dirty

        return float(brentq(objective, -0.50, 2.00, xtol=tol, maxiter=200))

    def solve_ytw(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        clean_price: float | Decimal,
    ) -> tuple[float, list[tuple[date, float]]]:
        """Compute Yield-to-Worst and per-exercise-date yields for callable/putable bonds."""
        ytm = self.solve_ytm(term_sheet, settlement_date, clean_price)
        if not term_sheet.call_put_schedule:
            return ytm, []

        full_schedule = generate_cash_flows(
            term_sheet,
            settlement_date=settlement_date,
            calendar_registry=self.calendar_registry,
        )
        ai = compute_accrued_interest(
            term_sheet,
            settlement_date,
            cash_flows=full_schedule,
            calendar_registry=self.calendar_registry,
        )
        target_dirty = float(Decimal(str(clean_price)) + ai)
        m = float(term_sheet.effective_compounding_frequency)
        face_scale = term_sheet.face_value / Decimal("100")

        exercise_yields: list[tuple[date, float]] = []
        callable_yields: list[float] = [ytm]

        for entry in term_sheet.call_put_schedule:
            if entry.exercise_date <= settlement_date or entry.exercise_date >= term_sheet.maturity_date:
                continue
            # Truncate schedule at exercise_date: coupons accrue on original face_value,
            # while principal redemption equals strike_price * face_scale.
            opt_cfs: list[CashFlow] = []
            for cf in full_schedule:
                if cf.payment_date <= settlement_date:
                    continue
                if cf.accrual_start >= entry.exercise_date:
                    break
                if cf.accrual_end <= entry.exercise_date:
                    redemption = (
                        entry.strike_price * face_scale
                        if cf.accrual_end == entry.exercise_date
                        else Decimal("0")
                    )
                    coupon_amt = Decimal("0") if cf.is_ex_dividend else cf.coupon_amount
                    opt_cfs.append(
                        CashFlow(
                            accrual_start=cf.accrual_start,
                            accrual_end=cf.accrual_end,
                            payment_date=cf.payment_date,
                            accrual_factor=cf.accrual_factor,
                            coupon_rate=cf.coupon_rate,
                            coupon_amount=coupon_amt,
                            principal_amount=redemption,
                            remaining_notional=cf.remaining_notional,
                            is_stub=cf.is_stub,
                            is_ex_dividend=cf.is_ex_dividend,
                        )
                    )
                else:
                    # Partial period up to exercise_date
                    stub_alpha = year_fraction(
                        cf.accrual_start,
                        entry.exercise_date,
                        term_sheet.day_count,
                        ref_start=cf.accrual_start,
                        ref_end=cf.accrual_end,
                        frequency=max(1, term_sheet.frequency.value),
                    )
                    stub_coupon = cf.remaining_notional * cf.coupon_rate * stub_alpha
                    opt_cfs.append(
                        CashFlow(
                            accrual_start=cf.accrual_start,
                            accrual_end=entry.exercise_date,
                            payment_date=entry.exercise_date,
                            accrual_factor=stub_alpha,
                            coupon_rate=cf.coupon_rate,
                            coupon_amount=stub_coupon,
                            principal_amount=entry.strike_price * face_scale,
                            remaining_notional=cf.remaining_notional,
                            is_stub=True,
                            is_ex_dividend=False,
                        )
                    )
                    break

            if not opt_cfs:
                continue
            exponents = np.array(
                [float(e) for e in _compute_period_exponents_decimal(term_sheet, settlement_date, opt_cfs)],
                dtype=np.float64,
            )
            amounts = np.array([float(cf.total_amount) for cf in opt_cfs], dtype=np.float64)

            def opt_obj(rate: float) -> float:
                return float(np.dot(amounts, (1.0 + rate / m) ** (-exponents))) - target_dirty

            y_ex = float(brentq(opt_obj, -m + 1e-4, 5.0, xtol=1e-12, maxiter=200))
            exercise_yields.append((entry.exercise_date, y_ex))
            if entry.option_type == OptionType.CALL:
                callable_yields.append(y_ex)

        return min(callable_yields), exercise_yields


class VectorizedBatchPricer:
    """High-throughput cache-friendly SoA NumPy batch pricer & YTM solver."""

    def __init__(self, calendar_registry: CalendarRegistry = DEFAULT_CALENDARS) -> None:
        self.calendar_registry = calendar_registry
        self._exact = ExactBondPricer(calendar_registry=calendar_registry)

    def pack_portfolio(
        self,
        bonds: Sequence[BondTermSheet],
        settlement_date: date,
    ) -> dict[str, np.ndarray]:
        """Pack heterogeneous bonds into contiguous (N, max_cf) float64 SoA matrices."""
        n_bonds = len(bonds)
        all_cfs: list[list[CashFlow]] = []
        all_exps: list[list[Decimal]] = []
        ais = np.zeros(n_bonds, dtype=np.float64)
        comp_freqs = np.zeros(n_bonds, dtype=np.float64)
        init_guess = np.zeros(n_bonds, dtype=np.float64)
        max_cf = 1

        for i, bond in enumerate(bonds):
            schedule = generate_cash_flows(
                bond, settlement_date=settlement_date, calendar_registry=self.calendar_registry
            )
            ais[i] = float(
                compute_accrued_interest(
                    bond, settlement_date, cash_flows=schedule, calendar_registry=self.calendar_registry
                )
            )
            future = self._exact.future_cash_flows(bond, settlement_date)
            exps = _compute_period_exponents_decimal(bond, settlement_date, future) if future else []
            all_cfs.append(future)
            all_exps.append(exps)
            comp_freqs[i] = float(bond.effective_compounding_frequency)
            init_guess[i] = float(bond.coupon_rate) if bond.coupon_rate > 0 else 0.05
            if len(future) > max_cf:
                max_cf = len(future)

        amounts = np.zeros((n_bonds, max_cf), dtype=np.float64)
        exponents = np.zeros((n_bonds, max_cf), dtype=np.float64)
        times_act365 = np.zeros((n_bonds, max_cf), dtype=np.float64)
        mask = np.zeros((n_bonds, max_cf), dtype=np.float64)

        for i, (cfs, exps) in enumerate(zip(all_cfs, all_exps)):
            for j, (cf, exp) in enumerate(zip(cfs, exps)):
                amounts[i, j] = float(cf.total_amount)
                exponents[i, j] = float(exp)
                times_act365[i, j] = max(0.0, (cf.payment_date - settlement_date).days / 365.0)
                mask[i, j] = 1.0

        return {
            "amounts": np.ascontiguousarray(amounts),
            "exponents": np.ascontiguousarray(exponents),
            "times_act365": np.ascontiguousarray(times_act365),
            "mask": np.ascontiguousarray(mask),
            "accrued_interest": ais,
            "comp_freqs": comp_freqs,
            "init_guess": init_guess,
        }

    def price_packed_from_yields(
        self,
        packed: dict[str, np.ndarray],
        yields: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized pricing of N packed bonds from N yields -> (clean_prices, dirty_prices)."""
        amounts = packed["amounts"]
        exponents = packed["exponents"]
        mask = packed["mask"]
        m = packed["comp_freqs"][:, None]
        y = np.asarray(yields, dtype=np.float64)[:, None]

        base = 1.0 + y / m
        # exp(-exponents * log(base)) avoids pow overhead on large contiguous matrices
        dfs = np.exp(-exponents * np.log(base)) * mask
        dirty = np.einsum("ij,ij->i", amounts, dfs)
        clean = dirty - packed["accrued_interest"]
        return clean, dirty

    def price_packed_from_curve(
        self,
        packed: dict[str, np.ndarray],
        curve: YieldCurve,
        settlement_date: date,
        z_spreads: np.ndarray | float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized pricing of N packed bonds against a YieldCurve (+ optional Z-spreads)."""
        t_settle = curve.time_from_date(settlement_date)
        df_settle = curve.discount_factor(t_settle)
        dt = packed["times_act365"]
        t_curve = t_settle + dt
        dfs = (curve.discount_factors(t_curve) / df_settle) * packed["mask"]
        if np.any(z_spreads != 0.0):
            z = np.asarray(z_spreads, dtype=np.float64)
            if z.ndim == 1:
                z = z[:, None]
            dfs = dfs * np.exp(-z * dt)
        dirty = np.einsum("ij,ij->i", packed["amounts"], dfs)
        clean = dirty - packed["accrued_interest"]
        return clean, dirty

    def solve_ytm_batch(
        self,
        packed: dict[str, np.ndarray],
        clean_prices: np.ndarray,
        tol: float = 1e-10,
        max_iter: int = 25,
    ) -> np.ndarray:
        """Solve YTM simultaneously for N packed bonds via vectorized damped Newton-Raphson."""
        amounts = packed["amounts"]
        exponents = packed["exponents"]
        mask = packed["mask"]
        m = packed["comp_freqs"]
        target_dirty = np.asarray(clean_prices, dtype=np.float64) + packed["accrued_interest"]

        y = packed["init_guess"].copy()
        active = np.any(mask > 0, axis=1)
        y[~active] = 0.0

        for _ in range(max_iter):
            if not np.any(active):
                break
            idx = np.where(active)[0]
            yi = y[idx]
            mi = m[idx]
            base = 1.0 + yi / mi
            base = np.maximum(base, 1e-6)
            log_b = np.log(base)[:, None]
            dfs = np.exp(-exponents[idx] * log_b) * mask[idx]
            pv = np.einsum("ij,ij->i", amounts[idx], dfs)
            diff = pv - target_dirty[idx]

            converged = np.abs(diff) < tol
            active[idx[converged]] = False
            rem = ~converged
            if not np.any(rem):
                break

            rem_idx = idx[rem]
            dpv_dy = -np.einsum("ij,ij->i", amounts[rem_idx], exponents[rem_idx] * dfs[rem]) / (
                m[rem_idx] * base[rem]
            )
            safe_deriv = np.where(np.abs(dpv_dy) > 1e-14, dpv_dy, -1e-6)
            step = np.clip(diff[rem] / safe_deriv, -0.25, 0.25)
            y_next = np.clip(y[rem_idx] - step, -m[rem_idx] + 0.01, 5.0)
            y[rem_idx] = y_next

        # Scalar Brent fallback for any unconverged pathological bonds
        if np.any(active):
            for i in np.where(active)[0]:
                mi = m[i]
                am = amounts[i]
                ex = exponents[i]
                mk = mask[i]
                td = target_dirty[i]

                def obj(rate: float) -> float:
                    return float(np.dot(am, ((1.0 + rate / mi) ** (-ex)) * mk)) - td

                y[i] = float(brentq(obj, -mi + 1e-4, 5.0, xtol=tol))

        return y


class BinomialOASPricer:
    """Short-rate Ho-Lee binomial lattice for callable/putable bond pricing & OAS."""

    def __init__(self, steps_per_year: int = 12, volatility: float = 0.012) -> None:
        if steps_per_year < 1:
            raise ValueError("steps_per_year must be >= 1")
        if volatility < 0.0:
            raise ValueError("volatility must be non-negative")
        self.steps_per_year = steps_per_year
        self.volatility = volatility

    def price_with_oas(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        curve: YieldCurve,
        oas: float = 0.0,
    ) -> float:
        """Compute dirty price of callable/putable bond on calibrated Ho-Lee binomial tree."""
        t_mat = curve.time_from_date(term_sheet.maturity_date) - curve.time_from_date(settlement_date)
        if t_mat <= 0.0:
            return 0.0

        n_steps = max(4, int(round(t_mat * self.steps_per_year)))
        dt = t_mat / n_steps
        t_settle = curve.time_from_date(settlement_date)
        df_settle = curve.discount_factor(t_settle)

        # Calibrate Ho-Lee drift theta_k so risk-neutral zero-coupon bonds match curve
        dfs = np.array(
            [curve.discount_factor(t_settle + k * dt) / df_settle for k in range(n_steps + 1)],
            dtype=np.float64,
        )
        sig = self.volatility
        sqrt_dt = math.sqrt(dt)

        # Build short-rate lattice r[k, j] for step k=0..n_steps-1, node j=0..k
        # Forward calibration using Arrow-Debreu state prices Q[k, j]
        rates: list[np.ndarray] = []
        q_state = np.array([1.0], dtype=np.float64)

        for k in range(n_steps):
            target_df = dfs[k + 1]
            # At step k, r(k, j) = m_k + (2*j - k) * sig * sqrt_dt
            offsets = np.array([(2 * j - k) * sig * sqrt_dt for j in range(k + 1)], dtype=np.float64)

            def df_err(m_k: float) -> float:
                r_nodes = m_k + offsets
                return float(np.dot(q_state, np.exp(-r_nodes * dt))) - target_df

            m_k = float(brentq(df_err, -0.5, 1.0, xtol=1e-12))
            r_k = m_k + offsets
            rates.append(r_k)

            # Advance Arrow-Debreu prices
            next_q = np.zeros(k + 2, dtype=np.float64)
            step_disc = q_state * np.exp(-r_k * dt)
            next_q[:-1] += 0.5 * step_disc
            next_q[1:] += 0.5 * step_disc
            q_state = next_q

        # Map cash flows and exercise dates to nearest lattice steps
        schedule = generate_cash_flows(term_sheet, settlement_date=settlement_date)
        step_cf = np.zeros(n_steps + 1, dtype=np.float64)
        for cf in schedule:
            if cf.payment_date <= settlement_date or cf.is_ex_dividend:
                continue
            t_cf = curve.time_from_date(cf.payment_date) - t_settle
            step_idx = min(n_steps, max(1, int(round(t_cf / dt))))
            step_cf[step_idx] += float(cf.total_amount)

        call_strikes: dict[int, float] = {}
        put_strikes: dict[int, float] = {}
        face_scale = float(term_sheet.face_value / Decimal("100"))
        for opt in term_sheet.call_put_schedule:
            if opt.exercise_date <= settlement_date or opt.exercise_date >= term_sheet.maturity_date:
                continue
            t_opt = curve.time_from_date(opt.exercise_date) - t_settle
            step_idx = min(n_steps - 1, max(1, int(round(t_opt / dt))))
            ai = float(compute_accrued_interest(term_sheet, opt.exercise_date, cash_flows=schedule))
            dirty_strike = float(opt.strike_price) * face_scale + ai
            if opt.option_type == OptionType.CALL:
                call_strikes[step_idx] = min(call_strikes.get(step_idx, float("inf")), dirty_strike)
            else:
                put_strikes[step_idx] = max(put_strikes.get(step_idx, 0.0), dirty_strike)

        # Backward induction with option exercise boundaries
        values = np.full(n_steps + 1, step_cf[n_steps], dtype=np.float64)
        for k in range(n_steps - 1, -1, -1):
            disc = np.exp(-(rates[k] + oas) * dt)
            hold = 0.5 * (values[:-1] + values[1:]) * disc + step_cf[k]
            if k in call_strikes:
                hold = np.minimum(hold, call_strikes[k] + step_cf[k])
            if k in put_strikes:
                hold = np.maximum(hold, put_strikes[k] + step_cf[k])
            values = hold

        return float(values[0])

    def solve_oas(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        clean_price: float | Decimal,
        curve: YieldCurve,
    ) -> float:
        """Solve Option-Adjusted Spread (OAS) matching market clean_price on the binomial tree."""
        ai = float(compute_accrued_interest(term_sheet, settlement_date))
        target_dirty = float(Decimal(str(clean_price)) + Decimal(str(ai)))

        def obj(oas: float) -> float:
            return self.price_with_oas(term_sheet, settlement_date, curve, oas=oas) - target_dirty

        return float(brentq(obj, -0.30, 1.00, xtol=1e-9, maxiter=100))
