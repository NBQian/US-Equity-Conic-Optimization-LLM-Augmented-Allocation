# LLM-Augmented Black–Litterman Portfolio Optimization

**A parametric conic-optimization framework that turns qualitative LLM market views into portfolio allocations — with a robust SOCP refinement, a CVaR comparison at matched return, and a dual-variable diagnosis of why concentration limits work.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-138%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Solver: Clarabel](https://img.shields.io/badge/solver-Clarabel-orange.svg)](https://clarabel.org/)

Mean–variance optimization is exquisitely sensitive to its expected-return input. The optimizer treats `μ̂` as known, so estimation error isn't merely tolerated — it's actively exploited: assets whose returns happen to be overstated attract capital *because* they are overstated. Black–Litterman answers this by refusing to use sample means at all, taking a CAPM equilibrium as a Bayesian prior and updating it with the investor's views. Its practical constraint has always been that translating a qualitative belief into a `(P, Q, Ω)` triple is skilled human labour that doesn't scale.

This project tests whether an LLM can do that translation, and — because the obvious failure mode of an LLM forecaster is being confidently wrong — measures how much accuracy the framework actually needs.

📄 **[Read the report](reports/report/main.tex)** · 📓 **[Browse the notebook](notebooks/final_project.ipynb)** · 📊 **[All numbers as CSV](reports/results/)**

---

## Headline result

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sharpe-ranking-dark.png">
  <img alt="Out-of-sample Sharpe ratio by strategy. The four Black-Litterman strategies occupy the top four positions, from 1.74 down to 1.56; the best non-LLM baseline reaches 1.35 and the equal-weight benchmark 1.13." src="docs/figures/sharpe-ranking-light.png">
</picture>

The cleanest experiment in the project is the **BL vs CAPM** comparison: it holds the covariance estimator, constraint set, objective, and solver fixed, so the *only* difference is whether the LLM views enter.

| Comparison | Sharpe gap | ρ | Jobson–Korkie *p* | Bootstrap *p* |
|---|---|---|---|---|
| `BL_Sample` vs `CAPM_Sample` | **+0.70** | 0.81 | **0.011** | **0.012** |
| `BL_FF` vs `CAPM_FF` | **+0.60** | 0.81 | **0.031** | **0.037** |
| `BL_Sample` vs `RiskParity` | +0.59 | 0.69 | 0.091 | 0.055 |
| `BL_Sample` vs `EqualWeight` | +0.51 | 0.76 | 0.097 | 0.067 |
| `BL_Sample` vs `BL_FF` | +0.08 | 0.99 | 0.300 | 0.301 |

Adding LLM views to the equilibrium prior is significant. **Beating the equal-weight benchmark is not** — the point estimate favours Black–Litterman by half a Sharpe unit, but the noise bands overlap. That distinction is reported rather than smoothed over, and the choice of covariance estimator turns out not to matter at all here.

> **Two conventions, stated up front.** Sharpe and Sortino are **excess of the realized daily risk-free rate** (Fama–French `RF`, averaging 2.86% annualized as the front end went 0% → 5%+). Computing gross ratios against zero would raise the headline from 1.64 to 1.77 — an artefact of the convention, not the strategy. Annualized return is the **realized CAGR**, not the compounded arithmetic mean, which overstates by roughly σ²/2 (≈3pp at 24% vol).

---

## The honest part: these views had hindsight

The views were generated retrospectively — the LLM knew what happened in each month before writing its opinion of it. **A Sharpe of 1.64 is an upper bound, not a forecast.** Rather than bury that in a limitations section, the framework quantifies it: flip view directions with probability *p*, re-run, and measure the decay.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/stress-test-dark.png">
  <img alt="Sharpe ratio against the fraction of view directions randomly flipped. Performance degrades smoothly from 1.64 at zero flips to 0.59 at full inversion, crossing the equal-weight benchmark of 1.13 between 40% and 50% flips." src="docs/figures/stress-test-light.png">
</picture>

- **Degradation is smooth, not catastrophic.** As views become unreliable, `Ω` grows relative to the prior precision and the posterior reverts toward equilibrium. A framework that collapsed discontinuously would be unusable regardless of its peak.
- **The accuracy requirement is 50–60%.** The curve crosses equal weight between `p_flip = 0.4` (Sharpe 1.21) and `0.5` (Sharpe 0.97).
- **Even fully inverted views leave Sharpe at 0.59**, because the CAPM prior carries information independent of the views.

This converts "the views are retrospective, so the result is suspect" from a fatal objection into a measurable specification.

---

## The optimization result: pricing the concentration limit

The primal solution says what to hold. The **dual** says which constraints bind and what relaxing them is worth — information the weights alone don't contain.

For the box constraint `x ≤ u` with multiplier `λ_u ≥ 0`, complementary slackness forces `λ_u,i (u − x_i) = 0`, so the support of `λ_u` is exactly the set of capped assets and `Σᵢ λ_u,i` prices the constraint.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/shadow-price-dark.png">
  <img alt="Two panels. Left: the summed multiplier on the position cap falls to zero as the cap loosens. Right: in-sample objective and out-of-sample Sharpe indexed to the uncapped case, diverging — tightening the cap costs in-sample utility while raising realized Sharpe." src="docs/figures/shadow-price-light.png">
</picture>

| Cap *u* | Assets at cap | Σᵢ λ_u,i | In-sample objective | OOS Sharpe |
|---|---|---|---|---|
| 0.15 | 3.32 | 0.0921 | 0.1169 | **1.476** |
| 0.30 | 1.16 | 0.0111 | 0.1224 | 1.444 |
| 0.50 | 0.10 | 0.0008 | 0.1231 | 1.403 |
| 1.00 | 0.00 | 0.0000 | 0.1231 | 1.408 |

Read across: tightening the cap raises its shadow price eightfold and *lowers* the in-sample objective (necessarily — we're shrinking the feasible set), while **out-of-sample Sharpe moves the other way**.

A constraint with a positive shadow price whose enforcement nevertheless *improves* realized performance is not binding on economics — it is binding on noise. The multiplier measures how badly the optimizer wants to concentrate into whichever assets `μ_BL` currently overstates; the out-of-sample gain measures how wrong that impulse is. This localizes Michaud's error maximization to a specific constraint and prices it with that constraint's own dual variable.

---

## Robustness costs exactly one cone

The Black–Litterman posterior hands you a covariance *of the mean* for free. Feed it back as the uncertainty ellipsoid and the min–max collapses to a second-order cone program:

$$\max_x \quad \hat{\mu}^\top x \;-\; \kappa \lVert \Omega^{1/2} x \rVert_2 \;-\; \frac{\delta}{2} x^\top \Sigma x$$

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/kappa-sweep-dark.png">
  <img alt="Two panels. Left: Sharpe ratio against the uncertainty radius kappa, an inverted U peaking at 1.75 at kappa equals 1.0. Right: maximum drawdown against kappa, improving monotonically from -28.7% to -21.6%." src="docs/figures/kappa-sweep-light.png">
</picture>

Sharpe peaks at **κ ≈ 1** — one standard deviation of view uncertainty, which is the value a Bayesian would nominate a priori. Because `Ω` is a genuine posterior covariance, κ is measured in meaningful units rather than being a free parameter. Drawdown improves monotonically from −28.7% to −21.6%. The Sharpe gain isn't significant (*p* = 0.53) and isn't claimed; a 6-point drawdown reduction for the cost of one SOC is.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/risk-return-dark.png">
  <img alt="Scatter of realized CAGR against annualized volatility for all eleven strategies. The Black-Litterman cluster sits above and to the right of the benchmarks, with the robust variant achieving comparable return at markedly lower volatility." src="docs/figures/risk-return-light.png">
</picture>

---

## What the solver is actually doing

The formulations look similar in source and are very different programs after canonicalization:

| Formulation | Variables | Constraints | Zero cone | Nonneg. cone | SOC |
|---|---|---|---|---|---|
| Mean–variance utility | 70 | 106 | 36 | 70 | — |
| Min-variance @ target | 70 | 107 | 36 | 71 | — |
| **Robust mean–variance** | 71 | 142 | 36 | 70 | **1 × 36** |
| **Min-CVaR** | **288** | **575** | 1 | 574 | — |
| Mean–variance + L1 costs | 105 | 176 | 36 | 140 | — |

- **The variance objective never becomes a cone.** Clarabel accepts a quadratic objective natively, so `‖Lᵀx‖²` is absorbed into the objective's `P` matrix rather than lifted. That's the specific reason it's the right backend.
- **Robustness costs one SOC** of dimension `N+1`, which is why κ can be swept cheaply.
- **CVaR is the expensive one.** The Rockafellar–Uryasev lift adds `S+1` variables and `2S` rows — 5× larger, and it scales with the *scenario* count, not the asset count.

**Parametric compilation, measured rather than asserted:** building once with `cp.Parameter` inputs and updating values runs **2.70× faster** than rebuilding the graph per solve (3.40 ms vs 9.19 ms; both agree to 1.2e-4 in max weight). That matters because nothing here is a single run — the stress test is 45 backtests, the sensitivity grid 19, and the shrinkage CV solves ~1300 QPs in its inner loop. The full results pipeline runs in **97 seconds**.

```bash
python scripts/run_diagnostics.py      # reproduces this table + duals + benchmark
```

---

## Optimization techniques, and where each one lives

| Technique | Implementation |
|---|---|
| **Mean-variance / QP** | [`solvers.build_portfolio_solver`](src/pfopt/solvers.py) — variance × {utility, target-return, vol-cap} |
| **Transaction costs** | [`solvers.build_solver_with_tc`](src/pfopt/solvers.py) — L1 turnover penalty, stays a QP |
| **Factor models** | [`moments.fama_french_covariance`](src/pfopt/moments.py) — SVD-based OLS |
| **Bayesian estimation** | [`black_litterman`](src/pfopt/black_litterman.py) — posterior in Woodbury form |
| **Coherent risk (CVaR)** | [`solvers.solve_min_cvar`](src/pfopt/solvers.py) — Rockafellar–Uryasev LP |
| **Second-order cone programming** | [`solvers.build_robust_solver`](src/pfopt/solvers.py) — ellipsoidal uncertainty in μ |
| **Duality / sensitivity** | [`diagnostics`](src/pfopt/diagnostics.py) — shadow prices, binding sets, conic structure |
| **Newton's method** | [`benchmarks.risk_parity_weights`](src/pfopt/benchmarks.py) — log-barrier ERC with line search |
| **ML hyperparameter selection** | [`tuning.walk_forward_cv_lambda`](src/pfopt/tuning.py) — causal expanding-window CV |
| **Statistical inference** | [`inference`](src/pfopt/inference.py) — Jobson–Korkie–Memmel + stationary bootstrap |

**Black–Litterman uses the Woodbury identity.** The canonical posterior inverts two `N×N` matrices; the rearranged form inverts one `k×k` matrix where `k` is the number of active views — 1–3 instead of 35. [A test checks the two forms agree](tests/test_black_litterman.py) rather than taking the algebra on faith, and another asserts the τ-invariance that follows from Idzorek's Ω — which is *why* the report contains no τ sweep.

---

## Quick start

```bash
git clone https://github.com/<you>/llm-black-litterman-optimization.git
cd llm-black-litterman-optimization

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[data,notebook,dev]"

pytest                                    # 138 tests, ~15s, no network needed
python scripts/build_report_results.py    # every table in the report -> reports/results/
python scripts/run_diagnostics.py         # conic structure, duals, warm-start benchmark
python scripts/make_figures.py            # regenerate the README figures
```

```python
from pfopt import DEFAULT_CONFIG, DEFAULT_UNIVERSE, load_market_data, run_backtest
from pfopt.metrics import compute_metrics, metrics_table
from pfopt.views import load_views

data = load_market_data(cache_dir="data/cache")
result = run_backtest(data, DEFAULT_UNIVERSE, DEFAULT_CONFIG, load_views())

print(metrics_table([
    compute_metrics(result[s], result.weights[s], name=s, rf=data.rf_daily)
    for s in result.strategies
]).sort_values("Sharpe", ascending=False))
```

Sweeping a parameter never mutates shared state — `BacktestConfig` is frozen:

```python
for kappa in [0.0, 0.5, 1.0, 1.5, 2.0]:
    result = run_backtest(data, DEFAULT_UNIVERSE,
                          DEFAULT_CONFIG.with_(kappa_robust=kappa),
                          load_views(), strategies=["BL_Sample_Robust"])
```

Reading the duals of a single rebalance:

```python
from pfopt.diagnostics import constraint_duals

d = constraint_duals(mu_bl, Sigma, max_weight=0.30)
print(d.n_at_upper, d.total_cap_shadow_price)   # binding count, shadow price
```

---

## Repository layout

```
├── src/pfopt/                  # the library — no notebook logic lives here
│   ├── config.py               # frozen Universe / BacktestConfig dataclasses
│   ├── data.py                 # price + factor loading, alignment, Parquet cache
│   ├── moments.py              # lognormal projection, factor cov, shrinkage, jitter
│   ├── black_litterman.py      # (P, Q, Ω) construction; posterior mean and cov
│   ├── solvers.py              # parametric CVXPY builders (QP, LP, SOCP)
│   ├── diagnostics.py          # conic structure, duals, warm-start benchmark
│   ├── benchmarks.py           # equal weight, market cap, GMVP, risk parity
│   ├── backtest.py             # walk-forward engine
│   ├── metrics.py              # performance statistics (excess Sharpe, CAGR)
│   ├── inference.py            # Sharpe-difference significance tests
│   ├── frontier.py             # variance vs CVaR frontier comparison
│   ├── tuning.py               # walk-forward CV for shrinkage intensity
│   └── views.py                # view schema, loading, perturbation
├── tests/                      # 138 tests — property-based, fully offline
├── scripts/
│   ├── build_report_results.py # every table in the report, one reproducible run
│   ├── run_diagnostics.py      # optimization diagnostics
│   ├── run_backtest.py         # headline backtest and sweeps
│   ├── make_report_figures.py  # the report's nine exhibits
│   └── make_figures.py         # README figures (light + dark)
├── notebooks/final_project.ipynb   # orchestrates the library, renders exhibits
├── data/llm_views.json         # 54 LLM views across 35 months
├── reports/
│   ├── report/                 # the paper: main.tex + its nine figures
│   └── results/                # every published number as CSV + JSON
└── docs/figures/               # README figures
```

The split is deliberate: **the library holds all logic and is tested; the notebook only orchestrates and plots.** No number in the report is transcribed by hand — every table in `reports/report/main.tex` comes from `reports/results/`, and every figure is emitted by `scripts/make_report_figures.py`.

---

## Testing

```bash
pytest                    # everything
pytest -m "not slow"      # 122 unit tests, ~5s
pytest -m slow            # 16 backtest integration tests
```

No test touches the network — fixtures build synthetic prices from a genuine three-factor model, so the factor estimator has real structure to recover instead of fitting noise. Tests assert **properties that must hold at any optimum** rather than frozen weight vectors that would break on a solver upgrade without indicating a regression:

- The Woodbury posterior matches the canonical two-inverse formula, and is invariant to τ under Idzorek's Ω.
- **Shadow prices are validated against a finite-difference re-solve** of the perturbed problem — relaxing the cap by ε raises the optimum by ε·Σλ to first order.
- **Complementary slackness holds**: assets strictly inside the cap carry a zero multiplier.
- The robust solver collapses to mean–variance at κ = 0 and toward GMVP as κ → ∞, and adds exactly one SOC of dimension N+1.
- Risk parity equalizes risk contributions, and matches inverse-volatility weighting in the diagonal case where a closed form exists.
- Shrinkage at λ = 0 reproduces the unshrunk backtest exactly.

---

## Limitations

- **Retrospective views.** Quantified above, not eliminated. A production system needs LLM inference at each rebalance behind a strict information barrier.
- **Effective sample size.** 1290 daily observations overstate independence: weights are held 21 days, so there are 62 independent allocation decisions. The block bootstrap partly accounts for this; the Jobson–Korkie test does not. Significant results cluster at *p* ≈ 0.01–0.04, not a comfortable enough margin to survive any treatment of the effective sample size.
- **A re-run will not reproduce market-cap-dependent strategies exactly.** `yfinance` returns *current* `sharesOutstanding`, not a point-in-time series, so those weights drift between runs. The four strategies that ignore `w_mkt` reproduce to the digit — see [`reports/results/README.md`](reports/results/README.md).
- **35 US large-caps is a friendly setting.** At T/N ≈ 7 the sample covariance is well conditioned — exactly why the shrinkage experiment produced a *negative* result. Smaller universes would likely reverse it.
- **Turnover and capacity.** ~44% one-way monthly (≈530% annualized). At 10 bps the Sharpe cost is 0.035; at 50 bps it's five times that. Proportional costs only — no market impact, no capacity constraint, which is the first thing a large allocator would ask about.

---

## References

Black & Litterman (1992) · He & Litterman (1999) · Idzorek (2007) · Rockafellar & Uryasev (2000) · Artzner et al. (1999) · Ledoit & Wolf (2004) · Memmel (2003) · Politis & Romano (1994) · Ceria & Stubbs (2006) · DeMiguel, Garlappi & Uppal (2009) · Michaud (1989) · Goulart & Chen (2024)

Full citations in [`reports/report/main.tex`](reports/report/main.tex).

---

## License

MIT — see [LICENSE](LICENSE).

*Boqian (David) Niu*
