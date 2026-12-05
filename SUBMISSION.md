**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Arsh Baktoo  
**Institution & Roll Identifier:** VIT Bhopal | 23BCE10430  
**GitHub Repository Link:** https://github.com/arsh-baktoo/Yubi-assignment 
**Target Commit Hash:** bf885af23a04b0a11e03b7659f8bcbcc59216915  

---

### 1. Problem Definition
Fixed-income platforms require deterministic valuation across heterogeneous term sheets—day-count fractions, stubs, amortization, step-ups, floating caps/floors, ex-dividend windows, and embedded options—while maintaining microsecond single-bond accuracy, high batch throughput, and demand-elasticity analytics for primary issuance clearing.

### 2. Solution Approach with Use Case
- **Step 1 (Curve Construction):** Bootstrap discount factors $D(t)$ from T-bill, zero, and par quotes; fit a parametric Nelson-Siegel-Svensson (NSS) curve.
- **Step 2 (Schedule Generation):** Expand `BondTermSheet` into deterministic cash flows and accrued interest under market calendars.
- **Step 3 (Valuation & Risk):** Price straight, amortizing, step-up, FRN, and callable bonds; solve YTM, YTW, Z-spread, OAS, Duration, Convexity, DV01, and Key-Rate Durations (KRDs).
- **Step 4 (Demand Elasticity Clearing):** Fit bookbuilding/order-book demand $Q(P)$ to solve uniform clearing price $P^*$, yield $y^*$, and price/yield elasticities.
- **Trade-Off Rationale:** Decoupling an exact `Decimal` reference engine from a vectorized `NumPy` Structure-of-Arrays (SoA) batch kernel yields sub-picocent parity (`4.69e-13`) alongside 600×–870× batch speedups.

### 3. User Interface Design
A zero-friction CLI (`python -m bond_engine.cli --run-all`) outputs structured valuation tables, clearing stress scenarios, parity checks, and optional `--json-out` artifacts for downstream integration.

### 4. System Architecture & Technical Approach
- **Financial Math & Curves (`conventions.py`, `curves.py`):** Implements 7 day-count rules (`ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA` Rule 251, `30/360_US`, `30E/360`, `30E/360_ISDA`) with 50-digit `Decimal` precision, 5 business-day conventions, and sequential Brent par-bond bootstrapping with log-linear DF / cubic-spline interpolation.
- **Dual-Precision & Lattice (`pricing.py`, `risk.py`):** `ExactBondPricer` evaluates exact `Decimal` discounting; `VectorizedBatchPricer` packs schedules into contiguous `(N, max_cf)` `float64` arrays for `np.einsum` discounting and damped vectorized Newton-Raphson YTM solving with scalar Brent fallback. `BinomialOASPricer` calibrates a Ho-Lee short-rate lattice via Arrow-Debreu forward induction for callable/putable OAS.
- **Price Elasticity (`elasticity.py`):** Models Isoelastic $Q(P)=Q_0(P/P_0)^\varepsilon$, Logit S-curve $Q(P)=Q_{\max}/(1+e^{(P-P_{\text{mid}})/s})$, and PCHIP-smoothed empirical order books, linking yield elasticity to modified duration via $\varepsilon_y = -\varepsilon_P \cdot y \cdot D_{\text{Mod}} \cdot (P_{\text{dirty}}/P_{\text{clean}})$.

### 5. Invariants, Concurrency & Edge Conditions
- **Enforced Invariants:** (1) Conservation of principal ($\sum P_k = \text{Face}$); (2) Clean-dirty parity ($P_{\text{dirty}} - P_{\text{clean}} = AI$); (3) Strict price-yield monotonicity ($y_1 < y_2 \Rightarrow P(y_1) > P(y_2)$) and strict convexity; (4) Callable/putable bounds ($P_{\text{call}} \le P_{\text{straight}} \le P_{\text{put}}$); (5) KRD partition of unity ($\sum \text{KRD}_k \approx D_{\text{eff}}$); (6) Law of Demand ($dQ/dP \le 0$).
- **Edge & Adversarial Suite:** 25 `pytest` + Hypothesis property-based tests (60 randomized term-sheet examples) verify leap-year splits, EOM rolls, long stubs, ex-dividend negative AI, and `|P_vec - P_exact| < 1e-9`.

### 6. Empirical Benchmarks & Performance Metrics
*Environment:* Python 3.11.4, Windows AMD64, `numpy==2.1.1`, `scipy==1.14.1` (10,000 live heterogeneous bonds, 250-bond scalar sample):
- **Exact `Decimal` Scalar:** `p50 = 579.7 µs`, `p95 = 1947.6 µs`, `p99 = 3041.0 µs` (`1,268 bonds/s`).
- **Vectorized `NumPy` Batch:** Pricing `13.15 ms` (`760,265 bonds/s`, **599.5× speedup**); Batch YTM `123.84 ms` (`80,746 bonds/s`).
- **Numerical Parity:** Max `Decimal`-vs-`NumPy` clean-price drift `4.690e-13`; max YTM round-trip error `1.427e-12`.
- **100k-Bond Scale Run:** Vectorized pricing `91.50 ms` (`1,092,840 bonds/s`, **872.7× speedup**); Batch YTM `1,239.49 ms` (`80,679 bonds/s`).

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Exact `Decimal` arithmetic prevents IEEE-754 drift at ~580 µs/bond, whereas `float64` SoA matrices sacrifice arbitrary precision beyond 1e-12 for ~870× throughput. Dense `(N, max_cf)` padding trades modest RAM for contiguous SIMD execution.
- **10× Bottleneck & Remediation:** At 100,000 bonds, SoA compute takes `91.5 ms`, whereas cold Python `Decimal` schedule packing (`pack_portfolio`) takes **`46,135 ms`** (>99% of wall time). **Remediation:** (1) Hash-cache immutable packed SoA schedules by `(term_sheet_hash, settlement_date)`; (2) parallelize cold schedule generation across processes or Cython/Rust; (3) bucket by cash-flow length or use CSR sparse arrays to eliminate padding overhead.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Antigravity (Gemini 4 Hydrogen) for architectural scaffolding, mathematical verification, and Hypothesis test generation.
- **Diagnosed Flaws & Fixes:**
  1. *Callable YTW Coupon Scaling:* Initial `solve_ytw` replaced `face_value` with `strike_price * face_scale`, erroneously scaling intermediate coupons on premium calls (e.g., 101.50). Fixed by slicing the original schedule and overriding only the final redemption amount.
  2. *Matured-Bond Batch YTM Drift:* Initial 10k-bond benchmark reported `8.056e-02` YTM error on `BENCH-001023` (already matured before settlement). `solve_ytm_batch` left inactive rows at `init_guess = coupon_rate` instead of `0.0`. Fixed via `y[~active] = 0.0`, reducing round-trip error to `1.427e-12`.
