"""Yield curve construction, bootstrapping, interpolation, and parametric Nelson-Siegel-Svensson models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import math
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, least_squares

from bond_engine.conventions import year_fraction
from bond_engine.models import DayCountConvention, InterpolationMethod


@dataclass(frozen=True)
class MarketQuote:
    """Observed market instrument quote for curve bootstrapping."""

    tenor_years: float
    quote_type: str  # "ZERO", "TBILL", "PAR_BOND"
    rate: float  # annualized rate (decimal, e.g., 0.065 for 6.5%)
    frequency: int = 2
    compounding: str = "CONTINUOUS"  # "SIMPLE", "PERIODIC", "CONTINUOUS"


class YieldCurve:
    """Deterministic discount and zero-rate term structure with multiple interpolators."""

    def __init__(
        self,
        reference_date: date,
        tenors: Sequence[float],
        discount_factors: Sequence[float],
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
        day_count: DayCountConvention = DayCountConvention.ACT_365F,
    ) -> None:
        if len(tenors) != len(discount_factors):
            raise ValueError("tenors and discount_factors must have equal length")
        if len(tenors) == 0:
            raise ValueError("YieldCurve requires at least one pillar")

        t_list = [float(t) for t in tenors]
        df_list = [float(d) for d in discount_factors]

        if any(t < 0.0 for t in t_list):
            raise ValueError("Curve tenors must be non-negative")
        if any(d <= 0.0 for d in df_list):
            raise ValueError("Discount factors must be strictly positive")

        pairs = sorted(zip(t_list, df_list), key=lambda p: p[0])
        if pairs[0][0] > 0.0:
            pairs.insert(0, (0.0, 1.0))
        elif abs(pairs[0][1] - 1.0) > 1e-12:
            raise ValueError("Discount factor at t=0 must equal 1.0")

        # Validate strictly increasing tenors
        for i in range(1, len(pairs)):
            if pairs[i][0] <= pairs[i - 1][0]:
                raise ValueError(f"Duplicate or non-increasing tenor at {pairs[i][0]}")

        self.reference_date = reference_date
        self.interpolation = interpolation
        self.day_count = day_count
        self.tenors = np.array([p[0] for p in pairs], dtype=np.float64)
        self.dfs = np.array([p[1] for p in pairs], dtype=np.float64)
        self.log_dfs = np.log(self.dfs)

        # Compute continuously compounded zero rates for t > 0; extrapolate flat at t=0
        zeros = np.zeros_like(self.tenors)
        if len(self.tenors) > 1:
            zeros[1:] = -self.log_dfs[1:] / self.tenors[1:]
            zeros[0] = zeros[1]
        self.zero_rates = zeros

        self._spline: CubicSpline | None = None
        if self.interpolation == InterpolationMethod.CUBIC_SPLINE_ZERO and len(self.tenors) >= 3:
            self._spline = CubicSpline(self.tenors, self.zero_rates, bc_type="natural")

    def time_from_date(self, target_date: date) -> float:
        """Compute year fraction from curve reference_date to target_date."""
        if target_date <= self.reference_date:
            return 0.0
        return float(year_fraction(self.reference_date, target_date, self.day_count))

    def time_from_date_decimal(self, target_date: date) -> Decimal:
        """Compute exact Decimal year fraction from reference_date to target_date."""
        if target_date <= self.reference_date:
            return Decimal("0")
        return year_fraction(self.reference_date, target_date, self.day_count)

    def discount_factors(self, t: np.ndarray) -> np.ndarray:
        """Vectorized discount factor evaluation for an array of year fractions."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar_input = t_arr.ndim == 0
        t_flat = np.atleast_1d(t_arr)
        out = np.ones_like(t_flat, dtype=np.float64)

        pos = t_flat > 0.0
        if not np.any(pos):
            return out[0] if scalar_input else out

        tp = t_flat[pos]
        if len(self.tenors) == 1:
            out[pos] = 1.0
            return out[0] if scalar_input else out

        if self.interpolation in (
            InterpolationMethod.LOG_LINEAR_DF,
            InterpolationMethod.FLAT_FORWARD,
        ):
            # Linear interpolation of log(DF); flat forward extrapolation past last pillar
            log_df = np.interp(tp, self.tenors, self.log_dfs)
            beyond = tp > self.tenors[-1]
            if np.any(beyond):
                last_fwd = (self.log_dfs[-2] - self.log_dfs[-1]) / (
                    self.tenors[-1] - self.tenors[-2]
                )
                log_df[beyond] = self.log_dfs[-1] - last_fwd * (tp[beyond] - self.tenors[-1])
            out[pos] = np.exp(log_df)
        elif self.interpolation == InterpolationMethod.LINEAR_ZERO:
            r = np.interp(tp, self.tenors, self.zero_rates)
            out[pos] = np.exp(-r * tp)
        elif self.interpolation == InterpolationMethod.CUBIC_SPLINE_ZERO:
            if self._spline is not None:
                clipped = np.minimum(tp, self.tenors[-1])
                r = self._spline(clipped)
            else:
                r = np.interp(tp, self.tenors, self.zero_rates)
            out[pos] = np.exp(-r * tp)
        else:
            raise ValueError(f"Unsupported interpolation method: {self.interpolation}")

        return out[0] if scalar_input else out

    def discount_factor(self, t: float) -> float:
        """Scalar discount factor D(t)."""
        if t <= 0.0:
            return 1.0
        return float(self.discount_factors(np.array([t], dtype=np.float64))[0])

    def discount_factor_decimal(self, t: Decimal) -> Decimal:
        """High-precision Decimal discount factor matching the active interpolation scheme."""
        if t <= Decimal("0"):
            return Decimal("1")
        if self.interpolation in (
            InterpolationMethod.LOG_LINEAR_DF,
            InterpolationMethod.FLAT_FORWARD,
        ):
            tf = float(t)
            if len(self.tenors) == 1:
                return Decimal("1")
            if tf >= float(self.tenors[-1]):
                t0 = Decimal(str(self.tenors[-2]))
                t1 = Decimal(str(self.tenors[-1]))
                l0 = Decimal(str(self.log_dfs[-2]))
                l1 = Decimal(str(self.log_dfs[-1]))
                slope = (l1 - l0) / (t1 - t0)
                return (l1 + slope * (t - t1)).exp()
            idx = int(np.searchsorted(self.tenors, tf, side="right")) - 1
            idx = max(0, min(idx, len(self.tenors) - 2))
            t0 = Decimal(str(self.tenors[idx]))
            t1 = Decimal(str(self.tenors[idx + 1]))
            l0 = Decimal(str(self.log_dfs[idx]))
            l1 = Decimal(str(self.log_dfs[idx + 1]))
            w = (t - t0) / (t1 - t0)
            return (l0 + w * (l1 - l0)).exp()

        # Fallback for spline/linear-zero using exact Decimal exp of zero rate
        r = Decimal(str(self.zero_rate(float(t))))
        return (-r * t).exp()

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate at maturity t."""
        if t <= 0.0:
            return float(self.zero_rates[0])
        df = self.discount_factor(t)
        return -math.log(df) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate over [t1, t2]."""
        if t2 <= t1:
            raise ValueError("t2 must be strictly greater than t1")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return math.log(df1 / df2) / (t2 - t1)

    def shift(self, bps: float) -> YieldCurve:
        """Return a new YieldCurve shifted in parallel by bps basis points."""
        dy = bps * 1e-4
        new_dfs = np.ones_like(self.dfs)
        new_dfs[1:] = self.dfs[1:] * np.exp(-dy * self.tenors[1:])
        return YieldCurve(
            reference_date=self.reference_date,
            tenors=self.tenors,
            discount_factors=new_dfs,
            interpolation=self.interpolation,
            day_count=self.day_count,
        )

    def key_rate_shift(
        self,
        key_tenor: float,
        bps: float,
        key_tenors: Sequence[float],
    ) -> YieldCurve:
        """Apply a triangular tent shock centered at key_tenor across key_tenors."""
        sorted_keys = sorted(float(k) for k in key_tenors)
        if key_tenor not in sorted_keys:
            raise ValueError(f"key_tenor {key_tenor} must be in key_tenors")
        idx = sorted_keys.index(key_tenor)
        dy = bps * 1e-4

        # Evaluate original curve on dense union of pillars and key_tenors for accurate tent support
        union_tenors = np.unique(np.concatenate([self.tenors, np.array(sorted_keys, dtype=np.float64)]))
        base_dfs = self.discount_factors(union_tenors)

        left = sorted_keys[idx - 1] if idx > 0 else 0.0
        right = sorted_keys[idx + 1] if idx < len(sorted_keys) - 1 else float("inf")

        weights = np.zeros_like(union_tenors)
        for i, t in enumerate(union_tenors):
            if t <= 0.0:
                weights[i] = 0.0
            elif idx == 0 and t <= key_tenor:
                weights[i] = 1.0
            elif idx == len(sorted_keys) - 1 and t >= key_tenor:
                weights[i] = 1.0
            elif left < t <= key_tenor:
                weights[i] = (t - left) / (key_tenor - left)
            elif key_tenor < t < right:
                weights[i] = (right - t) / (right - key_tenor)

        shifted_dfs = base_dfs * np.exp(-dy * weights * union_tenors)
        shifted_dfs[0] = 1.0
        return YieldCurve(
            reference_date=self.reference_date,
            tenors=union_tenors,
            discount_factors=shifted_dfs,
            interpolation=self.interpolation,
            day_count=self.day_count,
        )


def bootstrap_curve(
    reference_date: date,
    quotes: Sequence[MarketQuote],
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    day_count: DayCountConvention = DayCountConvention.ACT_365F,
) -> YieldCurve:
    """Bootstrap a discount curve sequentially from zero/T-bill and par bond quotes."""
    if not quotes:
        raise ValueError("At least one market quote is required to bootstrap a curve")

    ordered = sorted(quotes, key=lambda q: q.tenor_years)
    tenors: list[float] = [0.0]
    dfs: list[float] = [1.0]

    for q in ordered:
        t = float(q.tenor_years)
        if t <= 0.0:
            raise ValueError(f"Quote tenor must be positive, got {t}")
        q_type = q.quote_type.upper()

        if q_type in ("ZERO", "TBILL", "DEPOSIT"):
            if q.compounding.upper() == "SIMPLE":
                df = 1.0 / (1.0 + q.rate * t)
            elif q.compounding.upper() == "PERIODIC":
                df = (1.0 + q.rate / q.frequency) ** (-q.frequency * t)
            else:
                df = math.exp(-q.rate * t)
            tenors.append(t)
            dfs.append(df)
        elif q_type in ("PAR_BOND", "SWAP"):
            freq = max(1, q.frequency)
            dt = 1.0 / freq
            # Payment grid back from T in steps of dt
            n_pay = max(1, round(t * freq))
            pay_times = [t - (n_pay - k) * dt for k in range(1, n_pay + 1)]
            pay_times = [pt for pt in pay_times if pt > 1e-9]
            if abs(pay_times[-1] - t) > 1e-9:
                pay_times.append(t)

            # Build temporary curve from already bootstrapped pillars
            known_curve = YieldCurve(reference_date, tenors, dfs, interpolation=interpolation, day_count=day_count)

            # Solve D(T) so par bond prices at 1.0 (handle cases where intermediate coupons > prev max tenor)
            def par_residual(df_t: float) -> float:
                if df_t <= 0.0:
                    return 1e6
                trial_curve = YieldCurve(
                    reference_date,
                    tenors + [t],
                    dfs + [df_t],
                    interpolation=interpolation,
                    day_count=day_count,
                )
                pv = 0.0
                prev_pt = 0.0
                for idx_p, pt in enumerate(pay_times):
                    alpha = pt - prev_pt
                    prev_pt = pt
                    cf = q.rate * alpha + (1.0 if idx_p == len(pay_times) - 1 else 0.0)
                    d = known_curve.discount_factor(pt) if pt <= tenors[-1] else trial_curve.discount_factor(pt)
                    pv += cf * d
                return pv - 1.0

            df = float(brentq(par_residual, 1e-6, 1.5, xtol=1e-12))
            tenors.append(t)
            dfs.append(df)
        else:
            raise ValueError(f"Unsupported quote_type: {q.quote_type}")

    return YieldCurve(
        reference_date=reference_date,
        tenors=tenors,
        discount_factors=dfs,
        interpolation=interpolation,
        day_count=day_count,
    )


@dataclass(frozen=True)
class NelsonSiegelSvenssonModel:
    """Parametric Nelson-Siegel-Svensson yield curve model."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float = 0.0
    tau1: float = 1.5
    tau2: float = 5.0

    def zero_rate(self, t: float | np.ndarray) -> float | np.ndarray:
        """Evaluate continuously compounded NSS zero rate at tenor(s) t."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        t_safe = np.maximum(np.atleast_1d(t_arr), 1e-8)

        x1 = t_safe / self.tau1
        f1 = (1.0 - np.exp(-x1)) / x1
        f2 = f1 - np.exp(-x1)

        x2 = t_safe / self.tau2
        f3 = ((1.0 - np.exp(-x2)) / x2) - np.exp(-x2)

        y = self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
        return float(y[0]) if scalar else y

    def to_yield_curve(
        self,
        reference_date: date,
        tenors: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0),
        interpolation: InterpolationMethod = InterpolationMethod.CUBIC_SPLINE_ZERO,
    ) -> YieldCurve:
        """Discretize NSS model onto a YieldCurve."""
        t_arr = np.array(tenors, dtype=np.float64)
        rates = np.asarray(self.zero_rate(t_arr), dtype=np.float64)
        dfs = np.exp(-rates * t_arr)
        return YieldCurve(reference_date, t_arr, dfs, interpolation=interpolation)

    @classmethod
    def fit(
        cls,
        tenors: Sequence[float],
        zero_rates: Sequence[float],
    ) -> NelsonSiegelSvenssonModel:
        """Fit NSS parameters to observed market zero rates via non-linear least squares."""
        t_arr = np.asarray(tenors, dtype=np.float64)
        y_arr = np.asarray(zero_rates, dtype=np.float64)
        if len(t_arr) < 4:
            raise ValueError("Need at least 4 tenors to fit NSS model")

        x0 = np.array([y_arr[-1], y_arr[0] - y_arr[-1], 0.0, 0.0, 1.5, 5.0])
        bounds = (
            np.array([-0.05, -0.5, -0.5, -0.5, 0.1, 0.2]),
            np.array([0.5, 0.5, 0.5, 0.5, 15.0, 30.0]),
        )

        def residuals(params: np.ndarray) -> np.ndarray:
            model = cls(*params.tolist())
            return np.asarray(model.zero_rate(t_arr), dtype=np.float64) - y_arr

        res = least_squares(residuals, x0=x0, bounds=bounds, xtol=1e-12, ftol=1e-12)
        return cls(*[float(v) for v in res.x])
