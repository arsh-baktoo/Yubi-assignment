"""Hypothesis property-based & adversarial invariant verification suite."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
import hypothesis.strategies as st
import numpy as np

from bond_engine.elasticity import IsoelasticDemandModel, LogitBookbuildingDemandModel
from bond_engine.models import BondTermSheet, DayCountConvention, Frequency
from bond_engine.pricing import ExactBondPricer, VectorizedBatchPricer
from bond_engine.schedule import compute_accrued_interest, generate_cash_flows


@st.composite
def random_bond_and_settlement(draw: st.DrawFn) -> tuple[BondTermSheet, date]:
    issue_offset = draw(st.integers(min_value=0, max_value=700))
    issue = date(2023, 1, 1) + timedelta(days=issue_offset)
    tenor_days = draw(st.integers(min_value=400, max_value=3650))
    maturity = issue + timedelta(days=tenor_days)
    settle_offset = draw(st.integers(min_value=1, max_value=tenor_days - 30))
    settlement = issue + timedelta(days=settle_offset)

    coupon_bps = draw(st.integers(min_value=0, max_value=1500))
    coupon = Decimal(coupon_bps) / Decimal("10000")
    freq = draw(st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY, Frequency.ZERO]))
    dc = draw(
        st.sampled_from(
            [
                DayCountConvention.ACT_360,
                DayCountConvention.ACT_365F,
                DayCountConvention.ACT_ACT_ISDA,
                DayCountConvention.ACT_ACT_ICMA,
                DayCountConvention.THIRTY_360_US,
                DayCountConvention.THIRTY_E_360,
            ]
        )
    )
    bond = BondTermSheet(
        bond_id="HYP-BOND",
        issue_date=issue,
        maturity_date=maturity,
        face_value=Decimal("100"),
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
    )
    return bond, settlement


@settings(max_examples=60, deadline=None)
@given(
    bond_settle=random_bond_and_settlement(),
    y1=st.floats(min_value=0.005, max_value=0.12, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=0.002, max_value=0.08, allow_nan=False, allow_infinity=False),
)
def test_price_yield_monotonicity_convexity_and_parity(
    bond_settle: tuple[BondTermSheet, date],
    y1: float,
    dy: float,
) -> None:
    bond, settlement = bond_settle
    y2 = y1 + dy
    y_mid = 0.5 * (y1 + y2)

    pricer = ExactBondPricer()
    vec = VectorizedBatchPricer()

    # Invariant 1: Conservation of Principal
    cfs = generate_cash_flows(bond, settlement_date=settlement)
    assert sum((cf.principal_amount for cf in cfs), Decimal("0")) == bond.face_value

    # Invariant 2: Clean-Dirty-Accrued Accounting Identity & Determinism
    c1_a, d1_a, ai_a = pricer.clean_price_from_yield(bond, settlement, y1)
    c1_b, d1_b, ai_b = pricer.clean_price_from_yield(bond, settlement, y1)
    assert c1_a == c1_b and d1_a == d1_b and ai_a == ai_b
    assert abs((d1_a - ai_a) - c1_a) < Decimal("1e-20")
    assert ai_a == compute_accrued_interest(bond, settlement, cash_flows=cfs)

    # Invariant 3: Strict Price-Yield Monotonicity (Zero-Arbitrage)
    d2 = pricer.dirty_price_from_yield(bond, settlement, y2)
    assert d1_a > d2 > Decimal("0")

    # Invariant 4: Strict Positive Convexity of Straight Bonds (Jensen's Inequality)
    d_mid = pricer.dirty_price_from_yield(bond, settlement, y_mid)
    assert d_mid < Decimal("0.5") * (d1_a + d2)

    # Invariant 5: Exact Decimal vs Vectorized NumPy Parity & YTM Round-Trip
    packed = vec.pack_portfolio([bond], settlement)
    clean_v, dirty_v = vec.price_packed_from_yields(packed, np.array([y1], dtype=np.float64))
    assert abs(float(c1_a) - clean_v[0]) < 1e-9
    assert abs(float(d1_a) - dirty_v[0]) < 1e-9

    solved_y = vec.solve_ytm_batch(packed, clean_v)[0]
    assert abs(solved_y - y1) < 1e-8


@settings(max_examples=50, deadline=None)
@given(
    p1=st.floats(min_value=60.0, max_value=110.0),
    dp=st.floats(min_value=0.1, max_value=30.0),
    elast=st.floats(min_value=-40.0, max_value=-0.2),
    scale=st.floats(min_value=0.5, max_value=10.0),
)
def test_law_of_demand_and_elasticity_sign_invariants(
    p1: float, dp: float, elast: float, scale: float
) -> None:
    p2 = p1 + dp
    iso = IsoelasticDemandModel(base_price=100.0, base_quantity=500.0, elasticity=elast)
    assert iso.quantity(p1) > iso.quantity(p2) > 0.0
    assert iso.point_elasticity(p1) < 0.0

    logit = LogitBookbuildingDemandModel(max_quantity=1000.0, midpoint_price=100.0, scale=scale)
    assert logit.quantity(p1) >= logit.quantity(p2) >= 0.0
    assert logit.point_elasticity(p1) <= 0.0
