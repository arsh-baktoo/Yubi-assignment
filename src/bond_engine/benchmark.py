"""Quantitative latency, throughput, and numerical parity benchmark harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
import platform
import time

import numpy as np

from bond_engine.models import BondTermSheet, DayCountConvention, Frequency
from bond_engine.pricing import ExactBondPricer, VectorizedBatchPricer


@dataclass(frozen=True)
class BenchmarkReport:
    """Empirical performance and numerical parity metrics."""

    python_version: str
    platform_info: str
    n_bonds_batch: int
    exact_scalar_p50_us: float
    exact_scalar_p95_us: float
    exact_scalar_p99_us: float
    exact_scalar_throughput_bps: float
    pack_time_ms: float
    vec_price_time_ms: float
    vec_price_throughput_bps: float
    vec_ytm_solve_time_ms: float
    vec_ytm_throughput_bps: float
    speedup_vs_exact: float
    max_abs_parity_drift: float
    max_ytm_roundtrip_err: float


def _build_synthetic_portfolio(n_bonds: int, seed: int = 42) -> tuple[list[BondTermSheet], np.ndarray]:
    """Generate N deterministic heterogeneous live bonds across maturities, coupons, and conventions."""
    rng = np.random.default_rng(seed)
    base_issue = date(2024, 1, 15)
    day_counts = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]

    bonds: list[BondTermSheet] = []
    yields = np.empty(n_bonds, dtype=np.float64)

    for i in range(n_bonds):
        tenor_years = int(rng.integers(3, 18))
        issue = base_issue + timedelta(days=int(rng.integers(0, 180)))
        mat = date(issue.year + tenor_years, issue.month, min(28, issue.day))
        cpn = Decimal(f"{rng.uniform(0.035, 0.11):.4f}")
        dc = day_counts[i % len(day_counts)]
        freq = freqs[i % len(freqs)]
        bonds.append(
            BondTermSheet(
                bond_id=f"BENCH-{i:06d}",
                issue_date=issue,
                maturity_date=mat,
                face_value=Decimal("100"),
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
            )
        )
        yields[i] = float(rng.uniform(0.03, 0.12))

    return bonds, yields


def run_benchmark(n_bonds: int = 10_000, scalar_sample: int = 250) -> BenchmarkReport:
    """Run latency, throughput, and Decimal-vs-NumPy parity benchmarks."""
    settlement = date(2026, 6, 15)
    bonds, yields = _build_synthetic_portfolio(n_bonds)

    exact = ExactBondPricer()
    vec = VectorizedBatchPricer()

    # 1. Exact Decimal scalar latency distribution on scalar_sample bonds
    scalar_latencies_us: list[float] = []
    exact_clean_prices: list[float] = []
    for b, y in zip(bonds[:scalar_sample], yields[:scalar_sample]):
        t0 = time.perf_counter_ns()
        clean, _, _ = exact.clean_price_from_yield(b, settlement, y)
        t1 = time.perf_counter_ns()
        scalar_latencies_us.append((t1 - t0) / 1_000.0)
        exact_clean_prices.append(float(clean))

    lat_arr = np.array(scalar_latencies_us, dtype=np.float64)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))
    exact_total_s = float(np.sum(lat_arr)) / 1e6
    exact_tps = scalar_sample / max(1e-9, exact_total_s)

    # 2. Vectorized packing + batch pricing + batch YTM solving
    t_pack_0 = time.perf_counter()
    packed = vec.pack_portfolio(bonds, settlement)
    t_pack_1 = time.perf_counter()
    pack_ms = (t_pack_1 - t_pack_0) * 1000.0

    # Warmup single pass
    _ = vec.price_packed_from_yields(packed, yields)

    # Measure batch pricing over 5 repeats and take median
    price_times_ms: list[float] = []
    clean_vec = np.empty(n_bonds, dtype=np.float64)
    for _ in range(5):
        t0 = time.perf_counter()
        clean_vec, _ = vec.price_packed_from_yields(packed, yields)
        t1 = time.perf_counter()
        price_times_ms.append((t1 - t0) * 1000.0)
    vec_price_ms = float(np.median(price_times_ms))
    vec_price_tps = n_bonds / max(1e-9, vec_price_ms / 1000.0)

    # Measure batch YTM solver
    t_ytm_0 = time.perf_counter()
    solved_yields = vec.solve_ytm_batch(packed, clean_vec)
    t_ytm_1 = time.perf_counter()
    vec_ytm_ms = (t_ytm_1 - t_ytm_0) * 1000.0
    vec_ytm_tps = n_bonds / max(1e-9, vec_ytm_ms / 1000.0)

    # Verify numerical parity against ExactBondPricer & YTM round-trip
    parity_diff = float(np.max(np.abs(clean_vec[:scalar_sample] - np.array(exact_clean_prices))))
    ytm_roundtrip_err = float(np.max(np.abs(solved_yields - yields)))

    speedup = vec_price_tps / max(1e-9, exact_tps)

    return BenchmarkReport(
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.machine()}",
        n_bonds_batch=n_bonds,
        exact_scalar_p50_us=p50,
        exact_scalar_p95_us=p95,
        exact_scalar_p99_us=p99,
        exact_scalar_throughput_bps=exact_tps,
        pack_time_ms=pack_ms,
        vec_price_time_ms=vec_price_ms,
        vec_price_throughput_bps=vec_price_tps,
        vec_ytm_solve_time_ms=vec_ytm_ms,
        vec_ytm_throughput_bps=vec_ytm_tps,
        speedup_vs_exact=speedup,
        max_abs_parity_drift=parity_diff,
        max_ytm_roundtrip_err=ytm_roundtrip_err,
    )


def main() -> None:
    report = run_benchmark(n_bonds=10_000, scalar_sample=250)
    print("=== Yubi Bond Pricing Engine — Empirical Benchmark ===")
    print(f"Environment     : Python {report.python_version} ({report.platform_info})")
    print(f"Batch Size      : {report.n_bonds_batch:,} heterogeneous bonds")
    print(
        f"Exact Decimal   : p50={report.exact_scalar_p50_us:.1f} us | "
        f"p95={report.exact_scalar_p95_us:.1f} us | "
        f"p99={report.exact_scalar_p99_us:.1f} us | "
        f"{report.exact_scalar_throughput_bps:,.0f} bonds/s"
    )
    print(f"SoA Pack Time   : {report.pack_time_ms:.2f} ms")
    print(
        f"Vec Price Kernel: {report.vec_price_time_ms:.2f} ms "
        f"({report.vec_price_throughput_bps:,.0f} bonds/s)"
    )
    print(
        f"Vec YTM Solver  : {report.vec_ytm_solve_time_ms:.2f} ms "
        f"({report.vec_ytm_throughput_bps:,.0f} bonds/s)"
    )
    print(f"Speedup Factor  : {report.speedup_vs_exact:,.1f}x vs Exact Scalar")
    print(f"Max Parity Drift: {report.max_abs_parity_drift:.3e} | YTM Round-Trip Err: {report.max_ytm_roundtrip_err:.3e}")


if __name__ == "__main__":
    main()
