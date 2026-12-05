# Yubi Engineering Campus Challenge — High-Precision Bond Pricing Engine

**Problem Statement 1:** Deterministic, high-throughput fixed-income pricing engine supporting market data bootstrapping, complex term-sheet conventions, day-count fractions, cash-flow schedules, risk sensitivities, and price elasticity of demand.

## Repository Architecture

```text
.
├── README.md              # Execution flow, architecture overview, and run commands
├── SUBMISSION.md          # Concise engineering write-up (<= 800 words)
├── Dockerfile             # Reproducible container using pinned requirements.lock
├── Makefile               # One-command automation targets (run, test, bench, docker-run)
├── pyproject.toml         # Pinned package metadata and dependencies
├── uv.lock                # Exact cross-platform dependency lockfile
├── requirements.lock      # SHA256-hashed pip requirements for container builds
├── src/bond_engine/
│   ├── models.py          # Immutable domain models (BondTermSheet, CashFlow, ValuationResult)
│   ├── conventions.py     # 7 day-count conventions, 5 business-day rules, holiday calendars
│   ├── schedule.py        # Cash-flow schedules (stubs, EOM, step-up, amortization, FRN, ex-div)
│   ├── curves.py          # Yield-curve bootstrapping, interpolators, NSS model, KRD shocks
│   ├── pricing.py         # Dual-precision: Exact Decimal pricer, NumPy SoA batch, Binomial OAS
│   ├── risk.py            # Macaulay/Modified/Effective Duration, Convexity, DV01, KRDs
│   ├── elasticity.py      # Price elasticity of demand, bookbuilding calibration, market clearing
│   ├── benchmark.py       # Latency (p50/p95/p99), throughput, and parity benchmark harness
│   └── cli.py             # End-to-end sample evaluation pipeline
└── tests/                 # Unit, edge-case, and Hypothesis property-based invariant tests
```

## Architectural Execution Flow

1. **Market Data & Bootstrapping (`curves.py`)**: Sequentially bootstraps discount factors $D(t)$ from T-bill/zero quotes and par bonds, fits a smooth Nelson-Siegel-Svensson curve, and supports parallel and triangular tent key-rate shocks.
2. **Schedule & Convention Engine (`conventions.py`, `schedule.py`)**: Generates exact `Decimal` cash-flow schedules across `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`, and `30E/360_ISDA`, handling short/long stubs, EOM rules, holiday calendars, step-up coupons, principal amortization, capped/floored FRNs, and ex-dividend windows.
3. **Dual-Precision Pricing & OAS (`pricing.py`)**:
   - `ExactBondPricer`: 50-digit `Decimal` reference engine guaranteeing deterministic parity.
   - `VectorizedBatchPricer`: Packs heterogeneous schedules into contiguous `(N, max_cf)` Structure-of-Arrays (SoA) `float64` matrices for >750k–1M bonds/s pricing and >80k bonds/s batch YTM solving.
   - `BinomialOASPricer`: Calibrated Ho-Lee short-rate lattice for callable/putable bond pricing and OAS.
4. **Risk & Demand Elasticity (`risk.py`, `elasticity.py`)**: Computes Duration, Convexity, DV01, KRD partition-of-unity sensitivities, and couples modified duration with Isoelastic, Logit Bookbuilding, and Order-Book Ladder demand curves for primary issuance clearing.

## One-Command Execution Routine

Run the complete end-to-end pipeline (curve bootstrapping, multi-convention portfolio valuation, demand elasticity clearing, and 10,000-bond benchmark) in ~10 seconds:

```bash
uv run --frozen python -m bond_engine.cli --run-all
```

Or using `make` / `docker`:

```bash
make run
```

```bash
docker build -t yubi-bond-engine:latest . && docker run --rm yubi-bond-engine:latest
```

## Running Tests & Benchmarks

```bash
# Run full unit, edge-case, and Hypothesis invariant test suite
uv run --frozen pytest -v

# Run standalone performance and parity benchmark
uv run --frozen python -m bond_engine.benchmark
```
