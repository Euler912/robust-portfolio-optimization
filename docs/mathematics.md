# Mathematical formulation

Let `r₁, …, r_T ∈ ℝⁿ` denote daily simple asset returns, `μ̂` their sample mean and `S` the unbiased sample covariance. Assume `T > n` and `S ≻ 0`. Let `W = {w ≥ 0 : 1ᵀw = 1}`.

## Hotelling calibration

Under i.i.d. multivariate normal sampling with nonsingular population covariance,

![The scaled Hotelling T-squared statistic follows F with n and T-n degrees of freedom.](equations/hotelling.svg)

Consequently the joint confidence set is

![Confidence ellipsoid U; rho is the square root of n(T-1)/(T(T-n)) times the F quantile.](equations/confidence_set.svg)

For fixed `n, α`, `ρ = O(1/√T)`. This is frequentist coverage for a fixed mean under the stated assumptions, not a guarantee of realized returns. Financial returns need not satisfy those assumptions.

## Robust counterpart

Writing `m = μ̂ + ρ S^(1/2) u` with `‖u‖₂ ≤ 1`, the inner worst-case mean return is

![Worst-case expected return = estimated mean return minus rho times the Euclidean norm of S^(1/2) w.](equations/worst_case.svg)

The equality follows by Cauchy–Schwarz with the minimizing direction opposite `S^(1/2) w`. Thus

![Robust objective: estimated mean less rho times portfolio volatility and gamma/2 times portfolio variance.](equations/robust_objective.svg)

The classical objective sets `ρ = 0`. For `γ, ρ ≥ 0`, the robust objective is concave on the simplex. If `γ > 0` and `S ≻ 0`, strict concavity yields a unique maximizer. With `LᵀL = S`, CVXPY recognizes the norm representation `‖Lw‖₂` as disciplined convex programming.

## Equivalence to endogenous risk aversion

Let `w_R` maximize `J_R` on `W` and `σ_R = √(w_Rᵀ S w_R) > 0`. Define

![Effective risk aversion equals gamma plus rho divided by sigma_R.](equations/effective_sigma.svg)

At `w_R`, the gradient of the robust objective is

![The robust gradient at w_R equals the classical gradient at effective gamma.](equations/gradient.svg)

By concavity and convex feasibility, optimality is equivalent to the variational inequality `∇J_R(w_R)ᵀ(w − w_R) ≤ 0` for all `w ∈ W`. The same inequality therefore holds for `J_M(·; γ_eff)`, establishing that `w_R` is a classical Markowitz optimizer with this effective coefficient. This coefficient depends on the estimated covariance and solution each month; the robust strategy need not equal a fixed-gamma classical strategy over time. This is a structural explanation, not a claim of novelty or of inferior out-of-sample performance in every market.

As `γ → ∞` with `ρ`, `S` and `μ̂` fixed, division of the objectives by `γ` gives uniform convergence on compact `W` to `−wᵀSw/2`. A unique minimum-variance solution implies convergence of both optimizers to that solution. A more general uncertainty shape `Q` not proportional to `S` need not admit the same scalar risk-aversion interpretation.

## Walk-forward protocol

Use daily returns strictly before each execution date (first trading day of the month). Estimate `μ̂_t, S_t, ρ_t` from the expanding window, execute at that day's adjusted close, and hold to the next execution close. For cumulative simple asset returns `R_(t+1)` over the holding period, the zero-cost portfolio return is `w_tᵀ R_(t+1)`. Annualized Sharpe is approximated by `√12 × mean(r) / s_r` with zero risk-free rate. Cumulative return is `∏_t(1 + r_t) − 1`. Annualization assumes an approximately monthly sequence; serial dependence can invalidate the simple square-root scaling.
