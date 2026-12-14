"""Expanding-window comparison of Markowitz and Hotelling-robust portfolios."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import f

TICKERS = ['SPY', 'QQQ', 'AGG']
GAMMAS = [0, 1, 2, 4, 10, 20, 50, 100, 200, 500]
CONFIDENCES = [10, 25, 50, 70, 80, 90, 95, 99]
CAPITAL = 100_000.0
RISK_FREE_MONTHLY = 0.0
START, END = '2015-01-01', '2026-01-10'  # end exclusive


def hotelling_radius(T, n, alpha=0.05):
    if T <= n or not 0 < alpha < 1:
        raise ValueError('Require T > n and 0 < alpha < 1')
    return np.sqrt(n * (T - 1) / (T * (T - n)) * f.ppf(1 - alpha, n, T - n))


def optimize(mu, S, gamma, rho):
    import cvxpy as cp
    S = (S + S.T) / 2
    L = np.linalg.cholesky(S).T  # L.T @ L = S
    w = cp.Variable(len(mu), nonneg=True)
    objective = mu @ w - rho * cp.norm(L @ w, 2) - gamma / 2 * cp.quad_form(w, S)
    problem = cp.Problem(cp.Maximize(objective), [cp.sum(w) == 1])
    assert problem.is_dcp()
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(problem.status)
    weights = np.asarray(w.value).ravel()
    if not np.isclose(weights.sum(), 1, atol=1e-7) or np.any(weights < -1e-7):
        raise RuntimeError('Infeasible numerical solution')
    weights = np.maximum(weights, 0)
    return weights / weights.sum()


def download_prices():
    import yfinance as yf
    data = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)
    if data.empty:
        raise RuntimeError('No prices returned')
    prices = data['Close'][TICKERS].dropna().sort_index()
    if prices.empty or not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise ValueError('Invalid price data')
    return prices


def build_windows(prices, initial_months=12):
    """Signal uses data strictly before execution date; trade at that day's close."""
    prices = prices.sort_index()
    daily = prices.pct_change(fill_method=None).dropna()
    dates = prices.groupby(prices.index.to_period('M')).head(1).index
    if len(dates) < initial_months + 2:
        raise ValueError('Insufficient history')
    windows = []
    for start, end in zip(dates[initial_months:-1], dates[initial_months+1:]):
        train = daily.loc[daily.index < start]
        assert train.index.max() < start
        T, n = train.shape
        windows.append(dict(start=start, end=end, T=T, n=n,
                            mu=train.mean().to_numpy(), S=train.cov().to_numpy(),
                            realized=(prices.loc[end] / prices.loc[start] - 1).to_numpy()))
    return windows


def evaluate(windows, gamma, confidence=None):
    """One monthly-rebalanced, fully invested, long-only strategy; zero trading costs."""
    records, weights = [], []
    for d in windows:
        rho = 0.0 if confidence is None else hotelling_radius(d['T'], d['n'], 1-confidence/100)
        w = optimize(d['mu'], d['S'], gamma, rho)
        records.append(dict(date=d['end'], portfolio_return=w @ d['realized'],
                            SPY=d['realized'][0], rho=rho, T=d['T']))
        weights.append(pd.Series(w, index=TICKERS, name=d['start']))
    return pd.DataFrame(records).set_index('date'), pd.DataFrame(weights)


def metrics(returns):
    r = np.asarray(returns, dtype=float)
    cumulative = np.prod(1+r)-1
    excess = r - RISK_FREE_MONTHLY
    sd = np.std(excess, ddof=1)
    return {'Cumulative Return (%)': 100*cumulative,
            'Annualized Sharpe': np.sqrt(12)*excess.mean()/sd if sd > 0 else np.nan,
            'Final Portfolio Value ($)': CAPITAL*(1+cumulative)}


def baseline(windows, gamma=4, confidence=95):
    m, wm = evaluate(windows, gamma)
    r, wr = evaluate(windows, gamma, confidence)
    returns = pd.DataFrame({'Markowitz': m.portfolio_return, 'Robust': r.portfolio_return, 'SPY': m.SPY})
    comparison = pd.DataFrame({name: metrics(returns[name]) for name in ['Markowitz','Robust']}).T
    return returns, wm, wr, comparison


def sensitivity(windows, gammas=GAMMAS, confidences=CONFIDENCES):
    rows = []
    for gamma in gammas:
        classical, _ = evaluate(windows, gamma)
        cm = metrics(classical.portfolio_return)
        for confidence in confidences:
            robust, _ = evaluate(windows, gamma, confidence)
            rm = metrics(robust.portfolio_return)
            row = {'Gamma':gamma, 'Confidence Level (%)':confidence, 'Alpha':1-confidence/100}
            for key in cm:
                row[f'Markowitz {key}'] = cm[key]
                row[f'Robust {key}'] = rm[key]
            row['Delta Sharpe'] = rm['Annualized Sharpe'] - cm['Annualized Sharpe']
            row['Delta Cumulative'] = rm['Cumulative Return (%)'] - cm['Cumulative Return (%)']
            row['Delta Final Value'] = rm['Final Portfolio Value ($)'] - cm['Final Portfolio Value ($)']
            rows.append(row)
    return pd.DataFrame(rows)


def plot_heatmaps(summary, output_dir=None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    specs = [('Delta Sharpe', 'Sharpe difference', '.3f'),
             ('Delta Cumulative', 'Cumulative return difference (percentage points)', '.2f'),
             ('Delta Final Value', 'Final value difference ($)', '.0f')]
    for column, label, fmt in specs:
        grid = summary.pivot(index='Gamma', columns='Confidence Level (%)', values=column)
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.heatmap(grid, annot=True, fmt=fmt, cmap='RdYlGn', center=0, ax=ax,
                    cbar_kws={'label': label}, linewidths=.5)
        ax.set_title('Robust minus classical Markowitz: '+label)
        ax.tick_params(axis='y', labelrotation=0)
        fig.tight_layout()
        if output_dir is not None:
            fig.savefig(Path(output_dir) / (column.lower().replace(' ','_')+'.png'), dpi=160)
        plt.show()


def main():
    out = Path('results/generated')
    out.mkdir(parents=True, exist_ok=True)
    windows = build_windows(download_prices())
    r, wm, wr, comparison = baseline(windows)
    print(comparison.round(3))
    r.to_csv(out/'baseline_returns.csv')
    wm.to_csv(out/'classical_weights.csv')
    wr.to_csv(out/'robust_weights.csv')
    summary = sensitivity(windows)
    summary.to_csv(out/'sensitivity.csv', index=False)
    wins = (summary['Delta Sharpe'] > 0) & (summary['Delta Cumulative'] > 0)
    print(f'Joint wins: {wins.sum()} / {len(summary)}')
    plot_heatmaps(summary, out)


if __name__ == '__main__':
    main()
