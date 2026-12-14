# Robust Portfolio Optimization: The Price of Estimation Uncertainty

A mathematical and empirical comparison of classical Markowitz allocation and robust mean–variance optimization using a statistically calibrated Hotelling confidence ellipsoid.

**Research question:** Does protecting against uncertainty in estimated expected returns improve realized portfolio performance?

## Main finding

In a 10-year walk-forward experiment, the Hotelling-robust model generally underperformed the classical model at the same nominal risk-aversion parameter. The robust allocation was more defensive during equity-market declines, but this did not compensate for its lower overall return and Sharpe ratio in the tested setting.

| Metric (γ = 4, 95% confidence) | Markowitz | Robust |
|---|---:|---:|
| Cumulative return | 337.547% | 59.240% |
| Annualized Sharpe | 0.925 | 0.760 |
| Final value (initial USD 100,000) | USD 437,547 | USD 159,240 |
| Mean return in SPY down periods | -4.131% | -1.034% |

The robust strategy outperformed in 31 of 38 SPY-down periods at this setting. Across 80 gamma/confidence combinations, it outperformed on both cumulative return and Sharpe in only 8 cases, all at gamma = 200. The largest joint-winning final-value difference was approximately USD 69 over ten years on USD 100,000 initial capital. No statistical significance is claimed.

![Reported gamma sweep at 95% confidence](results/gamma_sweep_95.svg)

![Reported joint-winning parameter combinations](results/joint_wins_grid.svg)

## Model

The portfolio is long-only and fully invested. Given estimated daily mean μ̂, covariance S, risk aversion γ and confidence radius ρ, solve

![Maximize estimated mean return minus uncertainty penalty and variance penalty, over long-only fully invested weights.](docs/equations/objective.svg)

The classical benchmark sets ρ = 0. The robust model computes the radius using Hotelling's T² distribution. A Cholesky factorization turns the square-root term into a convex norm; the resulting concave maximization is solved using CVXPY and CLARABEL.

A key structural result is that the robust optimizer also solves a classical Markowitz problem with effective risk aversion

![Effective gamma = gamma + rho / sqrt(w_R transpose S w_R).](docs/equations/effective_gamma.svg)

The robust penalty and variance penalty share the same covariance geometry. Consequently the robust model changes the point selected along the estimated mean–variance frontier rather than creating a fundamentally different frontier. Effective risk aversion is endogenous and can vary over time. See [the mathematical derivations](docs/mathematics.md) for the proof and assumptions.

## Experiment design

- Assets: SPY (S&P 500), QQQ (Nasdaq-100), AGG (US aggregate bonds).
- Daily adjusted closing prices from January 2015 through early January 2026; 12 initial months of estimation and 120 out-of-sample holding periods in the reported run.
- Expanding estimation window; monthly rebalancing at the first trading day's close. Signals use returns dated strictly before execution.
- Same asset universe, execution timing and nominal gamma for both strategies; no short selling or leverage.
- Gamma grid: 0, 1, 2, 4, 10, 20, 50, 100, 200, 500. Confidence levels: 10%, 25%, 50%, 70%, 80%, 90%, 95%, 99%.
- Initial capital: USD 100,000; transaction costs and risk-free rate set to zero for this initial experiment.

## Reproduce

```bash
python -m pip install -r requirements.txt
python backtest.py
```

Alternatively open [backtesting.ipynb](backtesting.ipynb) or [sensitivity_analysis.ipynb](sensitivity_analysis.ipynb) in Jupyter/Colab, with backtest.py in the same directory. The first notebook computes the baseline and diagnostics; the second regenerates the complete sensitivity table and three delta heatmaps. The full sensitivity sweep solves 10,800 optimization problems for 120 holding periods and 10 gamma values (classical plus 8 robust levels); an internet connection is needed for data downloads. Install dependencies in Colab with `%pip install -r requirements.txt` after uploading/cloning the project.

## Files

- [backtest.py](backtest.py) — estimation, optimization, walk-forward evaluation and sensitivity analysis.
- [backtesting.ipynb](backtesting.ipynb) — baseline analysis with performance table, equity curves and weights.
- [sensitivity_analysis.ipynb](sensitivity_analysis.ipynb) — gamma/confidence grid and heatmaps.
- [docs/mathematics.md](docs/mathematics.md) — statistical calibration, convex reformulation and structural proof.
- [results/](results/) — reported output transcriptions, plots and provenance notes.
- [tests/](tests/) — numerical sanity checks for the radius, metrics, timing and optimizer equivalence.

## Limitations and next steps

This is an exploratory study, not an investment recommendation or a claim that robust optimization generally fails. The Hotelling confidence region has exact coverage under independent, identically distributed multivariate normal observations; asset returns may violate these assumptions. The comparison uses one small asset universe and one evaluation period. The 80 parameter settings share the same test data and are not independent trials. Transaction costs, actual risk-free returns, risk-matched comparisons and significance testing remain outstanding. Additional asset universes and untouched evaluation periods are needed before making general claims. Parameter selection based on this grid would require a separate test period.

The reported tables are transcribed from the original Colab runs. The full raw grid and original time series were not supplied with those outputs. The included code regenerates them rather than inventing missing observations; exact figures may vary as adjusted market data and package versions change. This reorganized version has not been rerun end-to-end on market data.

## References

- Markowitz, H. (1952). Portfolio Selection. *Journal of Finance*, 7(1), 77–91.
- Hotelling, H. (1931). The Generalization of Student's Ratio. *Annals of Mathematical Statistics*, 2(3), 360–378.
- Boyd, S., and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
