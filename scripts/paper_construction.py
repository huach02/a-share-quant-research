"""Construct small-account portfolios from a common, close-time stock ranking."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from additional_factors import market_residual
from paper_signals import close_matrix
from portfolio import select_weights


def risk_inputs(bars, market):
    stock_returns = close_matrix(bars).pct_change(fill_method=None)
    market_returns = market.pct_change(fill_method=None)
    residuals = stock_returns.apply(market_residual, args=(market_returns,))
    return stock_returns, market_returns, residuals.clip(upper=0.)


def downside_covariance(history, names):
    sample = history.loc[:, list(names)].tail(126)
    covariance = sample.cov(min_periods=80).to_numpy() * 252
    if not np.isfinite(covariance).all():
        return None
    # Shrink off-diagonal estimates and make the pairwise-complete estimate positive semidefinite.
    covariance = .50 * covariance + .50 * np.diag(np.diag(covariance))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    return (eigenvectors * eigenvalues.clip(min=1e-8)) @ eigenvectors.T


def bounded_risk_weights(reference, inputs, day):
    returns, market, downside = inputs
    covariance = downside_covariance(downside.loc[:day], reference.index)
    if covariance is None:
        return reference, None, False
    stock = returns.loc[:day, reference.index].tail(126)
    benchmark = market.reindex(stock.index)
    variance = stock.apply(lambda column: benchmark.where(column.notna()).var())
    beta = stock.apply(lambda column: column.cov(benchmark)).div(variance).to_numpy()
    if not np.isfinite(beta).all():
        return reference, None, False
    gross = float(reference.sum())
    weights = reference.to_numpy() / gross
    anchor_beta = float(beta @ weights)
    solution = minimize(
        lambda w: (float(w @ covariance @ w), 2 * covariance @ w), weights,
        jac=True, method='SLSQP', bounds=[(.07, .13)] * len(weights),
        constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1, 'jac': lambda w: np.ones_like(w)},
                     {'type': 'ineq', 'fun': lambda w: np.array([.05 + beta @ w - anchor_beta,
                                                               .05 - beta @ w + anchor_beta]),
                      'jac': lambda w: np.vstack((beta, -beta))}],
        options={'ftol': 1e-9, 'maxiter': 100},
    )
    target = solution.x
    accepted = (solution.success and abs(target.sum() - 1) < 1e-6 and np.all(target >= .07 - 1e-7) and
                np.all(target <= .13 + 1e-7) and abs(float(beta @ target) - anchor_beta) <= .05 + 1e-6)
    if not accepted:
        return reference, covariance, False
    return pd.Series(gross * target, index=reference.index), covariance, True


def paper_nav(account):
    return account['cash'] + sum(units * account['marks'][code] for code, units in account['units'].items())


def lot_aware_targets(scores, account, raw_close, exposure, size, retain):
    """Swap up to two new names for nearby ranks with materially less whole-lot loss."""
    ranking = scores.dropna().sort_index().sort_values(ascending=False, kind='stable')
    rank = {code: position for position, code in enumerate(ranking.index)}
    equal = select_weights(scores, account['units'], size, retain)
    selected = equal.index.to_list()
    target_yuan = paper_nav(account) * exposure / size
    lot = pd.Series(raw_close, dtype=float).mul(100).where(lambda price: price.gt(0))
    fillable = (target_yuan // lot).mul(lot).div(target_yuan)
    switched = 0
    for code in selected.copy():
        cover = fillable.get(code, np.nan)
        if code in account['units'] or not np.isfinite(cover) or cover >= .80:
            continue
        substitutes = [name for name in ranking.index[rank[code] + 1:rank[code] + 6]
                       if name not in selected and fillable.get(name, np.nan) >= cover + .10]
        if substitutes:
            selected[selected.index(code)] = substitutes[0]
            switched += 1
            if switched == 2:
                break
    return pd.Series(exposure / size, index=selected), switched


def target_risk(weights, covariance):
    if covariance is None:
        return None
    unit = (weights / weights.sum()).to_numpy()
    return float(np.sqrt(max(0., unit @ covariance @ unit)))


def cash_exposure_proxy(reference_cash_weight, candidate_cash_weight, market_return):
    return (reference_cash_weight - candidate_cash_weight) * market_return


def forward_attribution(history):
    result = {}
    for before, after in zip(history, history[1:]):
        if after.get('benchmark_return') is None:
            continue
        prior, current = before['books'], after['books']
        if 'candidate' not in prior or 'candidate' not in current:
            continue
        old_base, new_base = prior['candidate'], current['candidate']
        base_return = new_base['nav'] / old_base['nav'] - 1
        base_cash = old_base['cash'] / old_base['nav']
        for key, new in current.items():
            if key == 'candidate' or key not in prior:
                continue
            old = prior[key]
            if not (old['positions'] or new['positions'] or old_base['positions'] or new_base['positions']):
                continue
            observed = new['nav'] / old['nav'] - 1 - base_return
            market_proxy = cash_exposure_proxy(base_cash, old['cash'] / old['nav'], after['benchmark_return'])
            row = result.setdefault(key, {'days': 0, 'relative': 0., 'cash_proxy': 0., 'remainder': 0.})
            row['days'] += 1
            row['last'] = after['date']
            row['relative'] += observed
            row['cash_proxy'] += market_proxy
            row['remainder'] += observed - market_proxy
    return result
