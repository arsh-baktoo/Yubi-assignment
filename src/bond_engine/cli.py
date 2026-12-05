"""One-command end-to-end execution CLI for valuation, curve bootstrapping, elasticity, and benchmarking."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from decimal import Decimal
import json
from pathlib import Path

from bond_engine.benchmark import run_benchmark
from bond_engine.curves import MarketQuote, NelsonSiegelSvenssonModel, bootstrap_curve
from bond_engine.elasticity import (
    BidLevel,
    BookbuildingClearingEngine,
    LogitBookbuildingDemandModel,
    OrderBookDemandCurve,
)
from bond_engine.models import (
    AmortizationEntry,
    BondTermSheet,
    BusinessDayConvention,
    CallPutScheduleEntry,
    CouponStep,
    DayCountConvention,
    Frequency,
    InterpolationMethod,
    OptionType,
    StubType,
)
from bond_engine.pricing import BinomialOASPricer
from bond_engine.risk import value_bond


def build_sample_portfolio() -> tuple[date, list[BondTermSheet], dict[date, Decimal]]:
    """Construct a realistic multi-convention fixed-income evaluation portfolio."""
    settlement = date(2026, 6, 15)
    bonds = [
        BondTermSheet(
            bond_id="IN-GSEC-718-2033",
            issue_date=date(2023, 8, 14),
            maturity_date=date(2033, 8, 14),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0718"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar_name="IN_FIMMDA",
        ),
        BondTermSheet(
            bond_id="US-UST-450-2031",
            issue_date=date(2024, 5, 15),
            maturity_date=date(2031, 5, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0450"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.FOLLOWING,
            calendar_name="US_SIFMA",
        ),
        BondTermSheet(
            bond_id="YUBI-STEPUP-2030",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0750"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_365F,
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            calendar_name="IN_FIMMDA",
            step_schedule=(
                CouponStep(date(2027, 1, 15), Decimal("0.0825")),
                CouponStep(date(2028, 7, 15), Decimal("0.0900")),
            ),
        ),
        BondTermSheet(
            bond_id="INFRA-AMORT-2029",
            issue_date=date(2024, 3, 31),
            maturity_date=date(2029, 3, 31),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0840"),
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            amortization_schedule=(
                AmortizationEntry(date(2027, 3, 31), Decimal("0.25")),
                AmortizationEntry(date(2028, 3, 31), Decimal("0.25")),
            ),
        ),
        BondTermSheet(
            bond_id="CORP-STUB-30360",
            issue_date=date(2025, 2, 10),
            maturity_date=date(2029, 6, 30),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0680"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            stub_type=StubType.SHORT_FIRST,
        ),
        BondTermSheet(
            bond_id="CORP-FRN-CAPFLR",
            issue_date=date(2025, 1, 15),
            maturity_date=date(2028, 1, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0620"),
            frequency=Frequency.QUARTERLY,
            day_count=DayCountConvention.ACT_360,
            floating_spread=Decimal("0.0150"),
            floor_rate=Decimal("0.0650"),
            cap_rate=Decimal("0.0950"),
        ),
        BondTermSheet(
            bond_id="CALLABLE-AT1-2031",
            issue_date=date(2024, 6, 30),
            maturity_date=date(2031, 6, 30),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0875"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_365F,
            ex_dividend_days=7,
            call_put_schedule=(
                CallPutScheduleEntry(date(2028, 6, 30), Decimal("101.50"), OptionType.CALL),
                CallPutScheduleEntry(date(2029, 6, 30), Decimal("100.00"), OptionType.CALL),
            ),
        ),
        BondTermSheet(
            bond_id="ZERO-STRIPS-2032",
            issue_date=date(2022, 6, 15),
            maturity_date=date(2032, 6, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_ACT_ISDA,
        ),
    ]
    frn_fixings = {
        date(2025, 1, 15): Decimal("0.0630"),
        date(2026, 1, 15): Decimal("0.0650"),
        date(2026, 4, 15): Decimal("0.0640"),
    }
    return settlement, bonds, frn_fixings


def run_end_to_end(json_out: str | None = None) -> dict[str, object]:
    """Execute the full Yubi Bond Pricing Engine pipeline on sample market data."""
    settlement, bonds, frn_fixings = build_sample_portfolio()

    # 1. Bootstrap sovereign zero/discount curve from money-market + par bond quotes
    quotes = [
        MarketQuote(0.25, "TBILL", 0.0615, compounding="SIMPLE"),
        MarketQuote(0.50, "TBILL", 0.0625, compounding="SIMPLE"),
        MarketQuote(1.00, "ZERO", 0.0640, compounding="CONTINUOUS"),
        MarketQuote(2.00, "PAR_BOND", 0.0665, frequency=2),
        MarketQuote(3.00, "PAR_BOND", 0.0680, frequency=2),
        MarketQuote(5.00, "PAR_BOND", 0.0705, frequency=2),
        MarketQuote(7.00, "PAR_BOND", 0.0720, frequency=2),
        MarketQuote(10.0, "PAR_BOND", 0.0735, frequency=2),
    ]
    curve = bootstrap_curve(
        settlement,
        quotes,
        interpolation=InterpolationMethod.LOG_LINEAR_DF,
        day_count=DayCountConvention.ACT_365F,
    )
    nss = NelsonSiegelSvenssonModel.fit(
        curve.tenors[1:],
        [curve.zero_rate(float(t)) for t in curve.tenors[1:]],
    )

    print("=" * 84)
    print("YUBI HIGH-PRECISION BOND PRICING ENGINE — END-TO-END EVALUATION")
    print("=" * 84)
    print(f"Valuation Date : {settlement.isoformat()}")
    print(
        f"Bootstrapped   : {len(quotes)} quotes -> 1Y zero={curve.zero_rate(1.0)*100:.3f}%, "
        f"5Y zero={curve.zero_rate(5.0)*100:.3f}%, 10Y zero={curve.zero_rate(10.0)*100:.3f}%"
    )
    print(
        f"NSS Curve Fit  : beta0={nss.beta0:.4f}, beta1={nss.beta1:.4f}, "
        f"beta2={nss.beta2:.4f}, tau1={nss.tau1:.2f}y"
    )

    # 2. Value heterogeneous bond portfolio
    oas_pricer = BinomialOASPricer(steps_per_year=12, volatility=0.011)
    print("\n--- Portfolio Valuation & Risk Analytics (Spread = +65 bps over Sovereign) ---")
    header = (
        f"{'Bond ID':<18} {'Clean':>9} {'Dirty':>9} {'AI':>7} "
        f"{'YTM%':>7} {'YTW%':>7} {'ModDur':>7} {'Convx':>7} {'DV01':>7}"
    )
    print(header)
    print("-" * len(header))

    valuations = []
    for bond in bonds:
        res = value_bond(
            bond,
            settlement,
            curve,
            z_spread=0.0065,
            floating_index_rates=frn_fixings if bond.floating_spread is not None else None,
            oas_pricer=oas_pricer if bond.call_put_schedule else None,
        )
        # If callable, also compute OAS at the straight+65bps curve price for illustration
        ytw_str = f"{res.ytw*100:6.3f}%" if res.ytw is not None else "   N/A "
        print(
            f"{res.bond_id:<18} {float(res.clean_price):9.4f} {float(res.dirty_price):9.4f} "
            f"{float(res.accrued_interest):7.4f} {res.ytm*100:6.3f}% {ytw_str:>7} "
            f"{res.modified_duration:7.3f} {res.convexity:7.2f} {res.dv01:7.4f}"
        )
        valuations.append(
            {
                "bond_id": res.bond_id,
                "clean_price": str(round(res.clean_price, 6)),
                "dirty_price": str(round(res.dirty_price, 6)),
                "accrued_interest": str(round(res.accrued_interest, 6)),
                "ytm": round(res.ytm, 6),
                "ytw": round(res.ytw, 6) if res.ytw is not None else None,
                "modified_duration": round(res.modified_duration, 6),
                "effective_duration": round(res.effective_duration, 6),
                "convexity": round(res.convexity, 6),
                "dv01": round(res.dv01, 6),
                "krd_sum": round(sum(res.key_rate_durations.values()), 6),
            }
        )

    # 3. Price Elasticity of Demand & Primary Bookbuilding Clearing
    target_bond = bonds[2]  # YUBI-STEPUP-2030
    observed_prices = [98.0, 99.0, 100.0, 101.0, 102.0, 103.0]
    observed_demand = [680.0, 615.0, 520.0, 395.0, 265.0, 155.0]  # INR Cr
    logit_model = LogitBookbuildingDemandModel.fit(observed_prices, observed_demand)

    clearing_engine = BookbuildingClearingEngine()
    target_issuance = 450.0  # INR Cr
    clearing = clearing_engine.clear_issuance(target_bond, settlement, logit_model, target_issuance)
    shocks = clearing_engine.demand_shock_analysis(target_bond, settlement, logit_model, target_issuance)

    bids = [
        BidLevel("MF-ALPHA", 101.80, 110.0),
        BidLevel("INS-BETA", 101.20, 140.0),
        BidLevel("BANK-GAMMA", 100.60, 160.0),
        BidLevel("TREASURY-DELTA", 100.10, 130.0),
        BidLevel("WEALTH-EPSILON", 99.40, 120.0),
    ]
    order_book = OrderBookDemandCurve(bids)
    ob_clearing = clearing_engine.clear_issuance(target_bond, settlement, order_book, target_issuance)

    print("\n--- Price Elasticity of Demand & Primary Issuance Bookbuilding ---")
    print(
        f"Logit Bookbuilding Fit : Q_max={logit_model.max_quantity:.1f} Cr, "
        f"P_mid={logit_model.midpoint_price:.2f}, scale={logit_model.scale:.2f}"
    )
    print(
        f"Smooth Clearing (450Cr): P*={clearing.clearing_price:.4f}, "
        f"Y*={clearing.clearing_yield*100:.3f}%, "
        f"eps_P={clearing.price_elasticity:.3f}, eps_Y={clearing.yield_elasticity:.3f}, "
        f"BidToCover={clearing.bid_to_cover:.2f}x"
    )
    print(
        f"Order-Book Ladder      : P*={ob_clearing.clearing_price:.4f}, "
        f"Y*={ob_clearing.clearing_yield*100:.3f}%, "
        f"eps_P={ob_clearing.price_elasticity:.3f}, BidToCover={ob_clearing.bid_to_cover:.2f}x"
    )
    print("Demand Shock Stress    :", " | ".join(
        f"{int(m*100)}%->P*={r.clearing_price:.2f} (Y*={r.clearing_yield*100:.2f}%)"
        for m, r in shocks
    ))

    # 4. Quantitative Benchmark & Parity Verification
    bench = run_benchmark(n_bonds=10_000, scalar_sample=250)
    print("\n--- Dual-Precision Parity & High-Throughput Benchmark (10,000 Bonds) ---")
    print(
        f"Exact Decimal Latency  : p50={bench.exact_scalar_p50_us:.1f} us, "
        f"p95={bench.exact_scalar_p95_us:.1f} us, p99={bench.exact_scalar_p99_us:.1f} us "
        f"({bench.exact_scalar_throughput_bps:,.0f} bonds/s)"
    )
    print(
        f"Vectorized NumPy Batch : price={bench.vec_price_time_ms:.2f} ms "
        f"({bench.vec_price_throughput_bps:,.0f} bonds/s) | "
        f"YTM solve={bench.vec_ytm_solve_time_ms:.2f} ms ({bench.vec_ytm_throughput_bps:,.0f} bonds/s)"
    )
    print(
        f"Speedup vs Exact       : {bench.speedup_vs_exact:,.1f}x | "
        f"Decimal-vs-NumPy Drift: {bench.max_abs_parity_drift:.3e} | "
        f"YTM Round-Trip Err: {bench.max_ytm_roundtrip_err:.3e}"
    )
    print("=" * 84)

    summary = {
        "settlement_date": settlement.isoformat(),
        "valuations": valuations,
        "clearing": asdict(clearing),
        "order_book_clearing": asdict(ob_clearing),
        "benchmark": asdict(bench),
    }
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote JSON evaluation artifact to {out_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine CLI")
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Execute end-to-end curve bootstrapping, valuation, elasticity, and benchmark suite.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optional path to write structured JSON valuation & benchmark summary.",
    )
    args = parser.parse_args()
    run_end_to_end(json_out=args.json_out)


if __name__ == "__main__":
    main()
