import numpy as np
import pandas as pd
import pytest
from backtest import hotelling_radius, metrics, build_windows, optimize


def test_radius():
    assert hotelling_radius(251, 3) == pytest.approx(.17838, abs=1e-5)
    assert hotelling_radius(500, 3) < hotelling_radius(251, 3)
    assert hotelling_radius(251, 3, .01) > hotelling_radius(251, 3, .05)


def test_metrics():
    r = np.array([.1, -.1])
    assert metrics(r)['Cumulative Return (%)'] == pytest.approx(-1)
    assert metrics(r)['Final Portfolio Value ($)'] == pytest.approx(99_000)
    assert metrics(r)['Annualized Sharpe'] == pytest.approx(0)


def test_windows_no_lookahead():
    dates = pd.bdate_range('2015-01-01','2016-04-05')
    rng = np.random.default_rng(42)
    prices = pd.DataFrame(100*np.cumprod(1+rng.normal(.0002,.01,(len(dates),3)),axis=0),index=dates,columns=['SPY','QQQ','AGG'])
    windows = build_windows(prices)
    d = windows[0]
    daily = prices.pct_change(fill_method=None).dropna()
    np.testing.assert_allclose(d['mu'],daily.loc[daily.index<d['start']].mean())
    np.testing.assert_allclose(d['realized'],prices.loc[d['end']]/prices.loc[d['start']]-1)
    assert d['start'] < d['end']
    assert all(a['T']<b['T'] for a,b in zip(windows,windows[1:]))


def test_effective_gamma():
    pytest.importorskip('cvxpy')
    mu=np.array([.08,.06,.04])
    S=np.array([[.04,.004,.001],[.004,.01,.002],[.001,.002,.005]])
    gamma,rho=4,.15
    wr=optimize(mu,S,gamma,rho)
    effective=gamma+rho/np.sqrt(wr@S@wr)
    wm=optimize(mu,S,effective,0)
    np.testing.assert_allclose(wr,wm,atol=1e-3)
