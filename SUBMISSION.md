Submission Header: Problem 1 – High-Precision Bond Pricing Engine  
Candidate Name: Arsh Baktoo  
Institution & Roll Identifier: VIT | 23BCE10430  
GitHub Repository Link: https://github.com/arsh-baktoo/yubi-challenge  
Target Commit Hash: bf885af23a04b0a11e03b7659f8bcbcc59216915  

---

### 1. Problem Definition
Fixed-income platforms need deterministic bond valuation across varied term sheets—day-count rules, irregular stubs, amortization, step-up coupons, floating caps/floors, ex-dividend windows, and embedded call/put options—while keeping single-bond accuracy exact, batch throughput high, and primary-issuance demand elasticity measurable.

### 2. Solution Approach with Use Case
- Step 1 (Curve Construction): Bootstrap discount factors D(t) from T-bill, zero-coupon, and par-bond quotes, then fit a smooth Nelson-Siegel-Svensson (NSS) curve.
- Step 2 (Schedule Generation): Expand a BondTermSheet into deterministic coupon/principal cash flows and accrued interest under market holiday calendars.
- Step 3 (Valuation & Risk): Price straight, amortizing, step-up, FRN, and callable bonds; compute YTM, YTW, Z-spread, OAS, Macaulay/Modified/Effective Duration, Convexity, DV01, and Key-Rate Durations (KRDs).
- Step 4 (Demand Elasticity Clearing): Fit bookbuilding or order-book demand curves Q(P) to solve the uniform clearing price P*, clearing yield y*, and price/yield elasticities.
- Trade-Off Rationale: Separating an exact Decimal reference engine from a vectorized NumPy Structure-of-Arrays (SoA) batch kernel achieves 4.69e-13 numerical parity while delivering 600x–870x faster batch pricing.

### 3. User Interface Design
A single-command CLI (`python -m bond_engine.cli --run-all`) prints portfolio valuation tables, clearing stress tests, and parity benchmarks, with an optional `--json-out` flag for machine-readable output.

### 4. System Architecture & Technical Approach
- Financial Conventions & Curves (`conventions.py`, `curves.py`): Supports 7 day-count rules (ACT/360, ACT/365F, ACT/ACT_ISDA, ACT/ACT_ICMA Rule 251, 30/360_US, 30E/360, 30E/360_ISDA) at 50-digit Decimal precision, 5 business-day rules, and sequential par-bond bootstrapping with log-linear DF and cubic-spline interpolation.
- Dual-Precision & Binomial Lattice (`pricing.py`, `risk.py`): ExactBondPricer computes exact Decimal cash-flow discounting. VectorizedBatchPricer packs schedules into contiguous (N, max_cf) float64 matrices for vectorized discounting and damped Newton-Raphson YTM solving (with Brent fallback). BinomialOASPricer calibrates a Ho-Lee short-rate tree via Arrow-Debreu state prices to value callable/putable OAS.
- Price Elasticity (`elasticity.py`): Implements Isoelastic Q(P) = Q0 * (P / P0)^e, Logit S-curve Q(P) = Q_max / (1 + exp((P - P_mid) / s)), and PCHIP-smoothed order-book ladders, connecting yield elasticity to modified duration via eps_y = -eps_P * y * D_Mod * (P_dirty / P_clean).

### 5. Invariants, Concurrency & Edge Conditions
- Enforced Invariants:
  1. Conservation of principal: sum of principal repayments equals face value.
  2. Clean-dirty accounting identity: dirty_price - clean_price == accrued_interest.
  3. Strict price-yield monotonicity (y1 < y2 implies P(y1) > P(y2)) and strict convexity.
  4. Option price bounds: P_callable <= P_straight <= P_putable.
  5. KRD partition of unity: sum of key-rate durations approximates effective duration.
  6. Law of Demand: demand Q(P) is non-increasing in price and price elasticity <= 0.
- Testing Suite: 25 pytest and Hypothesis property-based tests (60 randomized term sheets) verify leap-year splits, EOM rolls, long stubs, ex-dividend negative accrued interest, and |P_vec - P_exact| < 1e-9.

### 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.11.4, Windows AMD64, numpy 2.1.1, scipy 1.14.1 (10,000 live heterogeneous bonds, 250-bond scalar sample):
- Exact Decimal Scalar: p50 = 569.6 us, p95 = 1903.1 us, p99 = 2121.3 us (1,321 bonds/s).
- Vectorized NumPy Batch: Pricing 10.92 ms (915,935 bonds/s, 693.6x speedup); Batch YTM 121.64 ms (82,208 bonds/s).
- Numerical Parity: Max Decimal-vs-NumPy clean-price drift 4.690e-13; max YTM round-trip error 1.427e-12.
- 100k-Bond Scale Run: Vectorized pricing 91.50 ms (1,092,840 bonds/s, 872.7x speedup); Batch YTM 1,239.49 ms (80,679 bonds/s).

### 7. Trade-Off Analysis & Scalability Limits
- Trade-Offs: Exact Decimal arithmetic avoids floating-point drift at ~570 us/bond, whereas float64 SoA matrices trade precision beyond 1e-12 for ~700x–870x throughput. Dense (N, max_cf) padding trades extra memory for contiguous SIMD execution.
- 10x Bottleneck & Remediation: At 100,000 bonds, vectorized pricing takes 91.5 ms, while cold Python Decimal schedule packing (`pack_portfolio`) takes 46,135 ms (>99% of total runtime). Remediation: (1) cache packed SoA arrays by (term_sheet_hash, settlement_date); (2) parallelize cold schedule generation across worker processes or move date-grid math to Cython/Rust; (3) bucket bonds by cash-flow length or use CSR sparse arrays to avoid padding waste.

### 8. AI Assistance Audit Log (Mandatory)
- Tools Utilized: Antigravity (Gemini 4 Hydrogen) for architectural scaffolding, mathematical checks, and Hypothesis test generation.
- Diagnosed Flaws & Fixes:
  1. Callable YTW Coupon Scaling: Initial `solve_ytw` replaced `face_value` with `strike_price * face_scale`, which scaled intermediate coupons by the call premium (e.g., 101.50 instead of 100). Fixed by slicing the original schedule and replacing only the final redemption amount.
  2. Matured-Bond Batch YTM Drift: Initial 10k-bond benchmark showed 8.056e-02 YTM error on `BENCH-001023` (already matured before settlement) because `solve_ytm_batch` left inactive rows at `init_guess = coupon_rate` instead of 0.0. Fixed via `y[~active] = 0.0`, lowering round-trip error to 1.427e-12.
