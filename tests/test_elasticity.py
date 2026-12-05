"""Tests for price elasticity of demand, bookbuilding calibration, and market clearing."""

from datetime import date
from decimal import Decimal

from bond_engine.elasticity import (
    BidLevel,
    BookbuildingClearingEngine,
    IsoelasticDemandModel,
    LogitBookbuildingDemandModel,
    OrderBookDemandCurve,
)
from bond_engine.models import BondTermSheet, DayCountConvention, Frequency


def test_isoelastic_fit_clearing_and_marginal_revenue() -> None:
    true_model = IsoelasticDemandModel(base_price=100.0, base_quantity=500.0, elasticity=-15.0)
    prices = [98.0, 99.0, 100.0, 101.0, 102.0]
    quantities = [true_model.quantity(p) for p in prices]

    fitted = IsoelasticDemandModel.fit(prices, quantities)
    assert abs(fitted.elasticity - (-15.0)) < 1e-9
    p_clear = fitted.clearing_price(400.0)
    assert abs(fitted.quantity(p_clear) - 400.0) < 1e-9
    assert abs(fitted.marginal_revenue(100.0) - 100.0 * (1.0 - 1.0 / 15.0)) < 1e-10


def test_logit_bookbuilding_revenue_max_where_elasticity_is_minus_one() -> None:
    model = LogitBookbuildingDemandModel(max_quantity=800.0, midpoint_price=101.0, scale=2.0)
    p_star, max_rev = model.maximize_proceeds_price(min_price=50.0, max_price=150.0)
    assert abs(model.point_elasticity(p_star) + 1.0) < 1e-6
    assert max_rev > model.quantity(p_star + 1.0) * (p_star + 1.0)
    assert max_rev > model.quantity(p_star - 1.0) * (p_star - 1.0)


def test_order_book_and_yield_elasticity_chain_rule() -> None:
    ref = date(2026, 6, 15)
    bond = BondTermSheet(
        bond_id="ELAST-BOND",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2030, 6, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_365F,
    )
    bids = [
        BidLevel("INV-1", 102.0, 100.0),
        BidLevel("INV-2", 101.0, 150.0),
        BidLevel("INV-3", 100.0, 200.0),
        BidLevel("INV-4", 99.0, 150.0),
    ]
    ob = OrderBookDemandCurve(bids)
    engine = BookbuildingClearingEngine()
    res = engine.clear_issuance(bond, ref, ob, target_quantity=350.0)

    # At 350 target: 100@102 + 150@101 + 200@100 = 450 >= 350 -> clears at 100.0
    assert res.clearing_price == 100.0
    assert res.cleared_quantity == 450.0
    assert res.price_elasticity <= 0.0
    assert res.yield_elasticity >= 0.0
