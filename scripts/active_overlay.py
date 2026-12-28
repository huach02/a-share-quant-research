"""Benchmark-relative, long-only target weights for the monthly simulator."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def equal_and_alpha(scores):
    reference = np.full(len(scores), 1 / len(scores))
    alpha = scores.rank(pct=True).to_numpy(dtype=float)
    return reference, alpha - alpha.mean()


def rank_tilt(day, scores, previous):
    reference, alpha = equal_and_alpha(scores)
    return pd.Series(reference * (1 + 1.8 * alpha), index=scores.index)


def compact_target(scores, previous, beta, *, retain=True):
    names = beta.reindex(scores.index).fillna(beta.median()).sort_index().sort_values(kind="stable").index
    selected = {}
    for bucket in np.array_split(names.to_numpy(), 4):
        ranked = scores.loc[bucket].sort_index().sort_values(ascending=False, kind="stable").index.tolist()
        keep = [name for name in ranked[:6] if previous.get(name, 0) > .0025][:4] if retain else []
        choices = keep + [name for name in ranked if name not in keep][:4 - len(keep)]
        selected.update(dict.fromkeys(choices, len(bucket) / (len(names) * len(choices))))
    return pd.Series(selected)


def risk_snapshots(bars, market, signal_dates):
    close = pd.DataFrame({code: frame["close"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    returns = close.pct_change(fill_method=None)
    benchmark = market.pct_change(fill_method=None)
    result = {}
    for day, signal in signal_dates.items():
        window = returns.loc[:signal].tail(126)
        index_window = benchmark.reindex(window.index)
        # Missing series during suspensions contribute a zero marked daily return.
        cov = window.fillna(0).cov() * 252
        cov = .5 * cov + .5 * pd.DataFrame(np.diag(np.diag(cov)), index=cov.index, columns=cov.columns)
        volatility = np.sqrt(np.diag(cov))
        beta = window.apply(lambda column: column.cov(index_window) / index_window.where(column.notna()).var())
        result[day] = cov, beta, pd.Series(volatility, index=cov.index)
    return result


def optimize_target(scores, previous, snapshot, turnover_penalty):
    names = scores.index
    reference, ranks = equal_and_alpha(scores)
    covariance, beta, volatility = snapshot
    covariance = covariance.loc[names, names].to_numpy()
    beta = beta.reindex(names).replace([np.inf, -np.inf], np.nan)
    beta = beta.fillna(beta.mean()).fillna(1.0).to_numpy(dtype=float)
    volatility = volatility.loc[names].to_numpy(dtype=float)
    vol_scale = max(volatility.std(), .01)
    styles = np.vstack((beta - beta.mean(), (volatility - volatility.mean()) / vol_scale))
    limits = np.array([.10, .20])
    prior = previous.reindex(names, fill_value=0).to_numpy(dtype=float)
    max_risk = .06
    name_cap = .06
    alpha = .10 * ranks

    def objective(weights):
        active = weights - reference
        trade = weights - prior
        smooth_trade = np.hypot(trade, .001)
        value = -alpha @ active + 1.5 * active @ covariance @ active + turnover_penalty * smooth_trade.sum()
        gradient = -alpha + 3 * covariance @ active + turnover_penalty * trade / smooth_trade
        return value, gradient

    def slack(weights):
        active = weights - reference
        exposure = styles @ active
        return np.r_[limits - exposure, limits + exposure, 100 * (max_risk ** 2 - active @ covariance @ active)]

    def constraint_gradient(weights):
        return np.vstack((-styles, styles, -200 * covariance @ (weights - reference)))

    constraints = [{"type": "eq", "fun": lambda weights: weights.sum() - 1, "jac": lambda weights: np.ones(len(weights))},
                   {"type": "ineq", "fun": slack, "jac": constraint_gradient}]
    solution = minimize(objective, reference, jac=True, method="SLSQP", bounds=[(0.0, name_cap)] * len(names),
                        constraints=constraints, options={"maxiter": 140, "ftol": 1e-9})
    weights = solution.x
    if not solution.success or slack(weights).min() < -1e-6 or abs(weights.sum() - 1) > 1e-7:
        raise ValueError(f"Active target could not converge: {solution.message}")
    active = weights - reference
    diagnostics = {"target_te": float(np.sqrt(max(0, active @ covariance @ active))),
                   "target_beta": float(styles[0] @ active), "volatility_tilt": float(styles[1] @ active),
                   "largest_weight": float(weights.max()), "effective_names": float(1 / sum(weights ** 2)),
                   "target_turnover": float(abs(weights - prior).sum() + previous.drop(names, errors="ignore").sum())}
    return pd.Series(weights, index=names), diagnostics


def completed_ic_weights(history, signal, priors):
    ready = history.loc[history["exit"].le(signal)].tail(24)
    if len(ready) < 12:
        return priors, pd.NaT
    mean_ic = ready[priors.index].mean().fillna(0).clip(-.08, .08)
    weights = priors * (1 + .25 * mean_ic / .08)
    return weights / weights.sum(), ready["exit"].max()
