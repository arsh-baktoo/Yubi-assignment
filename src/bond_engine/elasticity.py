"""Fixed-income price elasticity of demand, bookbuilding calibration, and issuance clearing engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Protocol, Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares

from bond_engine.models import BondTermSheet
from bond_engine.pricing import ExactBondPricer
from bond_engine.risk import analytical_duration_convexity


class DemandModel(Protocol):
    """Protocol for downward-sloping fixed-income demand curves Q(P)."""

    def quantity(self, price: float) -> float: ...
    def point_elasticity(self, price: float) -> float: ...
    def clearing_price(self, target_quantity: float) -> float: ...


@dataclass(frozen=True)
class BidLevel:
    """Single investor order-book bid (either price-denominated or yield-converted)."""

    investor_id: str
    bid_price: float
    quantity: float  # notional / units demanded at or below bid_price

    def __post_init__(self) -> None:
        if self.bid_price <= 0.0:
            raise ValueError(f"bid_price must be positive, got {self.bid_price}")
        if self.quantity <= 0.0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")


@dataclass(frozen=True)
class ClearingResult:
    """Market-clearing solution and elasticity diagnostics for bond issuance."""

    target_quantity: float
    clearing_price: float
    clearing_yield: float
    cleared_quantity: float
    bid_to_cover: float
    price_elasticity: float
    yield_elasticity: float
    marginal_revenue: float | None


@dataclass(frozen=True)
class IsoelasticDemandModel:
    """Constant-elasticity bond demand curve Q(P) = Q0 * (P / P0)^epsilon (epsilon < 0)."""

    base_price: float
    base_quantity: float
    elasticity: float  # strictly negative

    def __post_init__(self) -> None:
        if self.base_price <= 0.0:
            raise ValueError("base_price must be positive")
        if self.base_quantity <= 0.0:
            raise ValueError("base_quantity must be positive")
        if self.elasticity >= 0.0:
            raise ValueError(f"Price elasticity must be strictly negative, got {self.elasticity}")

    def quantity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("price must be positive")
        return self.base_quantity * ((price / self.base_price) ** self.elasticity)

    def point_elasticity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("price must be positive")
        return self.elasticity

    def arc_elasticity(self, price1: float, price2: float) -> float:
        """Midpoint (arc) price elasticity between price1 and price2."""
        q1, q2 = self.quantity(price1), self.quantity(price2)
        dq = q2 - q1
        dp = price2 - price1
        if abs(dp) < 1e-12:
            return self.point_elasticity(price1)
        return (dq / ((q1 + q2) / 2.0)) / (dp / ((price1 + price2) / 2.0))

    def clearing_price(self, target_quantity: float) -> float:
        if target_quantity <= 0.0:
            raise ValueError("target_quantity must be positive")
        return self.base_price * ((target_quantity / self.base_quantity) ** (1.0 / self.elasticity))

    def marginal_revenue(self, price: float) -> float:
        """Marginal revenue MR(P) = P * (1 + 1 / epsilon)."""
        return price * (1.0 + 1.0 / self.elasticity)

    @classmethod
    def fit(cls, prices: Sequence[float], quantities: Sequence[float]) -> IsoelasticDemandModel:
        """Calibrate isoelastic demand parameters via OLS in log-log space."""
        p = np.asarray(prices, dtype=np.float64)
        q = np.asarray(quantities, dtype=np.float64)
        if len(p) < 2 or len(p) != len(q):
            raise ValueError("Need at least 2 matching (price, quantity) points")
        if np.any(p <= 0.0) or np.any(q <= 0.0):
            raise ValueError("Observed prices and quantities must be positive")

        log_p = np.log(p)
        log_q = np.log(q)
        p0 = float(np.median(p))
        x = log_p - math.log(p0)
        slope, intercept = np.polyfit(x, log_q, 1)
        slope = min(float(slope), -1e-6)  # Enforce Law of Demand (dQ/dP < 0)
        q0 = math.exp(float(intercept))
        return cls(base_price=p0, base_quantity=q0, elasticity=slope)


@dataclass(frozen=True)
class LogitBookbuildingDemandModel:
    """Institutional S-curve demand model Q(P) = Q_max / (1 + exp((P - P_mid) / scale))."""

    max_quantity: float
    midpoint_price: float
    scale: float  # price dispersion > 0

    def __post_init__(self) -> None:
        if self.max_quantity <= 0.0:
            raise ValueError("max_quantity must be positive")
        if self.midpoint_price <= 0.0:
            raise ValueError("midpoint_price must be positive")
        if self.scale <= 0.0:
            raise ValueError("scale must be strictly positive")

    def quantity(self, price: float) -> float:
        if price <= 0.0:
            raise ValueError("price must be positive")
        z = (price - self.midpoint_price) / self.scale
        z = max(-500.0, min(500.0, z))
        return self.max_quantity / (1.0 + math.exp(z))

    def point_elasticity(self, price: float) -> float:
        q = self.quantity(price)
        return -(price / self.scale) * (1.0 - q / self.max_quantity)

    def clearing_price(self, target_quantity: float) -> float:
        if target_quantity <= 0.0 or target_quantity >= self.max_quantity:
            raise ValueError(
                f"target_quantity ({target_quantity}) must lie in (0, max_quantity={self.max_quantity})"
            )
        ratio = (self.max_quantity / target_quantity) - 1.0
        return self.midpoint_price + self.scale * math.log(ratio)

    def maximize_proceeds_price(self, min_price: float = 50.0, max_price: float = 150.0) -> tuple[float, float]:
        """Find revenue-maximizing issuance price P* where point elasticity approaches -1."""

        def foc(price: float) -> float:
            # First-order condition for max P * Q(P): 1 + epsilon(P) = 0
            return 1.0 + self.point_elasticity(price)

        p_star = float(brentq(foc, min_price, max_price, xtol=1e-10))
        return p_star, p_star * self.quantity(p_star)

    @classmethod
    def fit(cls, prices: Sequence[float], quantities: Sequence[float]) -> LogitBookbuildingDemandModel:
        """Calibrate S-curve bookbuilding parameters to observed demand levels."""
        p = np.asarray(prices, dtype=np.float64)
        q = np.asarray(quantities, dtype=np.float64)
        if len(p) < 3 or len(p) != len(q):
            raise ValueError("Need at least 3 matching (price, quantity) points")

        q_max0 = float(np.max(q)) * 1.15
        p_mid0 = float(np.median(p))
        scale0 = max(0.5, float(np.std(p)))
        x0 = np.array([q_max0, p_mid0, scale0])
        bounds = (np.array([float(np.max(q)), 1.0, 1e-3]), np.array([float(np.max(q)) * 10.0, 500.0, 100.0]))

        def res(params: np.ndarray) -> np.ndarray:
            qm, pm, sc = params
            z = np.clip((p - pm) / sc, -500.0, 500.0)
            pred = qm / (1.0 + np.exp(z))
            return pred - q

        sol = least_squares(res, x0=x0, bounds=bounds, xtol=1e-12, ftol=1e-12)
        return cls(max_quantity=float(sol.x[0]), midpoint_price=float(sol.x[1]), scale=float(sol.x[2]))


class OrderBookDemandCurve:
    """Non-parametric empirical demand ladder with monotone PCHIP interpolation."""

    def __init__(self, bids: Sequence[BidLevel]) -> None:
        if not bids:
            raise ValueError("OrderBookDemandCurve requires at least one bid")
        # Group bids at identical prices
        by_price: dict[float, float] = {}
        for b in bids:
            by_price[b.bid_price] = by_price.get(b.bid_price, 0.0) + b.quantity

        self.price_levels = np.array(sorted(by_price.keys()), dtype=np.float64)
        level_qty = np.array([by_price[p] for p in self.price_levels], dtype=np.float64)
        # Cumulative demand at price P = sum of bids >= P
        self.cum_quantities = np.cumsum(level_qty[::-1])[::-1]
        self.total_demand = float(self.cum_quantities[0])

        # Build monotone PCHIP interpolator across distinct cumulative points
        self._pchip: PchipInterpolator | None = None
        if len(self.price_levels) >= 2:
            self._pchip = PchipInterpolator(self.price_levels, self.cum_quantities, extrapolate=False)

    def quantity(self, price: float) -> float:
        """Exact step-function cumulative demand at price (sum of bids >= price)."""
        idx = int(np.searchsorted(self.price_levels, price, side="left"))
        if idx >= len(self.cum_quantities):
            return 0.0
        return float(self.cum_quantities[idx])

    def smooth_quantity(self, price: float) -> float:
        """Monotone PCHIP-smoothed demand quantity."""
        if price <= self.price_levels[0]:
            return float(self.cum_quantities[0])
        if price >= self.price_levels[-1]:
            return float(self.cum_quantities[-1])
        if self._pchip is not None:
            return float(self._pchip(price))
        return self.quantity(price)

    def point_elasticity(self, price: float, dp: float = 0.05) -> float:
        """Local symmetric finite-difference elasticity on smoothed monotone demand curve."""
        p_lo = max(1e-4, price - dp)
        p_hi = price + dp
        q_lo = self.smooth_quantity(p_lo)
        q_hi = self.smooth_quantity(p_hi)
        q_mid = max(1e-9, self.smooth_quantity(price))
        dq_dp = (q_hi - q_lo) / (p_hi - p_lo)
        return min(0.0, dq_dp * (price / q_mid))

    def clearing_price(self, target_quantity: float) -> float:
        """Highest uniform clearing price at which cumulative demand >= target_quantity."""
        if target_quantity <= 0.0:
            raise ValueError("target_quantity must be positive")
        if target_quantity > self.total_demand:
            raise ValueError(
                f"Insufficient demand ({self.total_demand}) to clear target_quantity ({target_quantity})"
            )
        # Since cum_quantities is descending, find last index where cum_qty >= target_quantity
        eligible = np.where(self.cum_quantities >= target_quantity - 1e-12)[0]
        return float(self.price_levels[eligible[-1]])


class BookbuildingClearingEngine:
    """Couples bond pricing & modified duration with price elasticity of demand clearing."""

    def __init__(self, pricer: ExactBondPricer | None = None) -> None:
        self.pricer = pricer or ExactBondPricer()

    def clear_issuance(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        demand_model: DemandModel,
        target_quantity: float,
    ) -> ClearingResult:
        """Solve market-clearing price, clearing yield, and dual price/yield elasticities."""
        p_clear = demand_model.clearing_price(target_quantity)
        q_clear = demand_model.quantity(p_clear)
        y_clear = self.pricer.solve_ytm(term_sheet, settlement_date, p_clear)
        eps_p = demand_model.point_elasticity(p_clear)

        ana = analytical_duration_convexity(term_sheet, settlement_date, y_clear)
        mod_dur = ana["modified_duration"]
        # Chain rule: eps_y = (dQ/Q)/(dy/y) = eps_P * (y / P) * (dP / dy) ≈ -eps_P * y * D_mod
        # Using exact dirty-to-clean price ratio for accuracy
        _, dirty, _ = self.pricer.clean_price_from_yield(term_sheet, settlement_date, y_clear)
        eps_y = -eps_p * y_clear * mod_dur * (float(dirty) / max(1e-9, p_clear))

        mr: float | None = None
        if abs(eps_p) > 1e-9:
            mr = p_clear * (1.0 + 1.0 / eps_p)

        total_bid_at_floor = (
            demand_model.total_demand
            if isinstance(demand_model, OrderBookDemandCurve)
            else demand_model.quantity(max(1.0, p_clear * 0.8))
        )
        btc = total_bid_at_floor / target_quantity

        return ClearingResult(
            target_quantity=target_quantity,
            clearing_price=p_clear,
            clearing_yield=y_clear,
            cleared_quantity=q_clear,
            bid_to_cover=btc,
            price_elasticity=eps_p,
            yield_elasticity=eps_y,
            marginal_revenue=mr,
        )

    def demand_shock_analysis(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        base_model: IsoelasticDemandModel | LogitBookbuildingDemandModel,
        target_quantity: float,
        shock_multipliers: Sequence[float] = (0.75, 0.90, 1.00, 1.10, 1.25),
    ) -> list[tuple[float, ClearingResult]]:
        """Stress-test clearing price and yield under proportional demand shocks."""
        results: list[tuple[float, ClearingResult]] = []
        for mult in shock_multipliers:
            if isinstance(base_model, IsoelasticDemandModel):
                shocked = IsoelasticDemandModel(
                    base_price=base_model.base_price,
                    base_quantity=base_model.base_quantity * mult,
                    elasticity=base_model.elasticity,
                )
            else:
                shocked = LogitBookbuildingDemandModel(
                    max_quantity=base_model.max_quantity * mult,
                    midpoint_price=base_model.midpoint_price,
                    scale=base_model.scale,
                )
            results.append((mult, self.clear_issuance(term_sheet, settlement_date, shocked, target_quantity)))
        return results
