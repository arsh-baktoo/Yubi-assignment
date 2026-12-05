"""Core immutable domain models for the Yubi High-Precision Bond Pricing Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum


class DayCountConvention(str, Enum):
    """Standard fixed-income day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    """Business-day date-rolling conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequency per annum."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    """Irregular coupon stub placement rules."""

    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class OptionType(str, Enum):
    """Embedded bond option right."""

    CALL = "CALL"
    PUT = "PUT"


class InterpolationMethod(str, Enum):
    """Yield / discount curve interpolation schemes."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"
    CUBIC_SPLINE_ZERO = "CUBIC_SPLINE_ZERO"
    FLAT_FORWARD = "FLAT_FORWARD"


@dataclass(frozen=True)
class CouponStep:
    """Step-up or step-down coupon schedule entry."""

    effective_date: date
    annual_rate: Decimal

    def __post_init__(self) -> None:
        if self.annual_rate < Decimal("0"):
            raise ValueError(f"Coupon step rate must be non-negative, got {self.annual_rate}")


@dataclass(frozen=True)
class AmortizationEntry:
    """Scheduled principal amortization event as a fraction of original face value."""

    payment_date: date
    principal_fraction: Decimal

    def __post_init__(self) -> None:
        if self.principal_fraction < Decimal("0") or self.principal_fraction > Decimal("1"):
            raise ValueError(
                f"Amortization principal_fraction must be in [0, 1], got {self.principal_fraction}"
            )


@dataclass(frozen=True)
class CallPutScheduleEntry:
    """Embedded call or put exercise window entry."""

    exercise_date: date
    strike_price: Decimal  # clean strike per 100 face value
    option_type: OptionType

    def __post_init__(self) -> None:
        if self.strike_price <= Decimal("0"):
            raise ValueError(f"Option strike_price must be positive, got {self.strike_price}")


@dataclass(frozen=True)
class BondTermSheet:
    """Complete deterministic specification of a fixed-income security."""

    bond_id: str
    issue_date: date
    maturity_date: date
    face_value: Decimal = Decimal("100")
    coupon_rate: Decimal = Decimal("0")
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = "NONE"
    eom_rule: bool = True
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    stub_type: StubType = StubType.SHORT_FIRST
    step_schedule: tuple[CouponStep, ...] = ()
    amortization_schedule: tuple[AmortizationEntry, ...] = ()
    floating_spread: Decimal | None = None
    cap_rate: Decimal | None = None
    floor_rate: Decimal | None = None
    call_put_schedule: tuple[CallPutScheduleEntry, ...] = ()
    ex_dividend_days: int = 0
    compounding_frequency: int | None = None

    def __post_init__(self) -> None:
        if not self.bond_id:
            raise ValueError("bond_id must be non-empty")
        if self.maturity_date <= self.issue_date:
            raise ValueError(
                f"maturity_date ({self.maturity_date}) must be strictly after issue_date ({self.issue_date})"
            )
        if self.face_value <= Decimal("0"):
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.coupon_rate < Decimal("0"):
            raise ValueError(f"coupon_rate must be non-negative, got {self.coupon_rate}")
        if self.ex_dividend_days < 0:
            raise ValueError(f"ex_dividend_days must be non-negative, got {self.ex_dividend_days}")
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (issue_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in [issue_date, maturity_date)")
        if self.cap_rate is not None and self.floor_rate is not None:
            if self.floor_rate > self.cap_rate:
                raise ValueError("floor_rate cannot exceed cap_rate")
        total_amort = sum((entry.principal_fraction for entry in self.amortization_schedule), Decimal("0"))
        if total_amort > Decimal("1") + Decimal("1e-9"):
            raise ValueError(f"Sum of amortization fractions ({total_amort}) cannot exceed 1.0")

    @property
    def effective_compounding_frequency(self) -> int:
        if self.compounding_frequency is not None:
            return self.compounding_frequency
        return self.frequency.value if self.frequency.value > 0 else 2


@dataclass(frozen=True)
class CashFlow:
    """Single deterministic bond cash-flow period."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    accrual_factor: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    remaining_notional: Decimal
    is_stub: bool = False
    is_ex_dividend: bool = False

    @property
    def total_amount(self) -> Decimal:
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True)
class ValuationResult:
    """Comprehensive valuation, yield, spread, and risk sensitivity output."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    ytm: float
    ytw: float | None
    z_spread: float | None
    oas: float | None
    macaulay_duration: float
    modified_duration: float
    effective_duration: float
    convexity: float
    dv01: float
    key_rate_durations: dict[float, float] = field(default_factory=dict)
