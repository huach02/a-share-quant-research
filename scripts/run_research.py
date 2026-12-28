"""Run fixed-specification walk-forward experiments and write local research outputs."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from download_panel import CACHE, CONFIG, ROOT
from portfolio import simulate
from research_panel import FEATURES, conversion_parameters, factor_scores, load_bars, make_monthly_panel

OUTPUT = ROOT / "reports/local/cross_section"
MODELS = ["factor", "ridge", "hgb", "equal_weight"]


def score_panel(panel, config):
    results = []
    for execution, batch in panel.groupby("execution"):
        if execution < pd.Timestamp(config["evaluation_start"]):
            continue
        cutoff = batch["signal"].iloc[0]
        # A complete label period must have ended before that month's decision.
        training = panel.loc[panel["exit"].le(cutoff)].dropna(subset=["target"])
        if training["signal"].nunique() < config["min_train_months"]:
            raise ValueError(f"Too few completed training periods before {cutoff.date()}")
        since = training["exit"].max()
        x, y = training[FEATURES], training["target"]
        batch = batch.assign(factor=factor_scores(batch),
                             equal_weight=0.0, train_rows=len(training), last_train_exit=since)
        models = {
            "ridge": Ridge(alpha=10),
            "hgb": HistGradientBoostingRegressor(max_iter=120, learning_rate=.04, max_leaf_nodes=7,
                                                 min_samples_leaf=60, l2_regularization=2.0,
                                                 early_stopping=False, random_state=42),
        }
        for name, model in models.items():
            model.fit(x, y)
            batch[name] = model.predict(batch[FEATURES])
        results.append(batch)
    return pd.concat(results, ignore_index=True)


def performance(frame, start, end=None):
    selected = frame.loc[frame.index >= pd.Timestamp(start)]
    if end is not None:
        selected = selected.loc[selected.index < pd.Timestamp(end)]
    if selected.empty:
        raise ValueError(f"Empty report period beginning {start}")
    returns = selected["return"]
    wealth = np.r_[1.0, (1 + returns).cumprod().to_numpy()]
    peak = np.maximum.accumulate(wealth)
    annualized = wealth[-1] ** (252 / len(returns)) - 1
    std = returns.std()
    return {"sessions": len(returns), "total_return": wealth[-1] - 1, "annualized": annualized,
            "max_drawdown": float((wealth / peak - 1).min()),
            "sharpe_rf0": np.sqrt(252) * returns.mean() / std if std > 0 else None,
            "annual_gross_turnover": selected["gross_turnover"].mean() * 252,
            "mean_cash": selected["cash_weight"].mean(), "blocked_orders": int(selected["blocked_orders"].sum())}


def rank_information_coefficient(scored):
    lines = []
    for date, month in scored.groupby("execution"):
        valid = month.dropna(subset=["forward_return"])
        for model in MODELS[:-1]:
            ic = valid[model].rank().corr(valid["forward_return"].rank()) if len(valid) > 2 else np.nan
            lines.append({"execution": date, "model": model, "ic": ic, "labeled": len(valid),
                          "eligible": len(month)})
    return pd.DataFrame(lines)


def paired_interval(a, b, start):
    joined = pd.concat([a["return"], b["return"]], axis=1).loc[start:].dropna()
    monthly = (1 + joined).groupby(joined.index.to_period("M")).prod() - 1
    diff = (monthly.iloc[:, 0] - monthly.iloc[:, 1]).to_numpy()
    n = len(diff)
    rng = np.random.default_rng(42)
    blocks = rng.integers(0, n, size=(4000, (n + 2) // 3, 1))
    indices = ((blocks + np.arange(3)) % n).reshape(4000, -1)[:, :n]
    lower, upper = np.quantile(diff[indices].mean(axis=1), [.025, .975])
    return {"months": n, "mean": float(diff.mean()), "lower": float(lower), "upper": float(upper)}


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    bars, index = load_bars(config)
    event = conversion_parameters(config, bars)
    panel = make_monthly_panel(bars, index, config, event)
    with threadpool_limits(2):
        scored = score_panel(panel, config)
    periods = {"walk_forward": (config["evaluation_start"], None),
               "development_check": (config["evaluation_start"], config["holdout_start"]),
               "test": (config["holdout_start"], None)}
    stats, base = [], {}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    legs = []
    for model in MODELS:
        schedules = {date: group.set_index("code")[model] for date, group in scored.groupby("execution")}
        variants = [(bps, True) for bps in config["cost_bps_per_side"]]
        if model != "equal_weight":
            variants.append((config["baseline_cost_bps"], False))
        for bps, retain in variants:
            daily, fills = simulate(bars, schedules, config, event, bps, equal_weight=model == "equal_weight", retain=retain)
            case = "buffer" if retain else "no_buffer"
            for name, (start, end) in periods.items():
                stats.append({"model": model, "bps_one_way": bps, "case": case, "period": name,
                              **performance(daily, start, end)})
            if bps == config["baseline_cost_bps"] and retain:
                base[model] = daily
                fills.to_csv(OUTPUT / f"fills_{model}.csv", index=False)
                legs.append(daily.assign(model=model))
    pd.concat(legs).to_csv(OUTPUT / "daily.csv", index_label="date")
    metrics = pd.DataFrame(stats)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    scored.to_csv(OUTPUT / "predictions.csv", index=False)
    ic = rank_information_coefficient(scored)
    ic.to_csv(OUTPUT / "rank_ic.csv", index=False)
    pd.DataFrame({"code": list(bars), "observed_sessions": [b["close"].notna().sum() for b in bars.values()],
                  "last_observation": [b["close"].last_valid_index() for b in bars.values()]}).to_csv(OUTPUT / "coverage.csv", index=False)
    checks = {
        "cohort_size": len(bars), "calendar_sessions": len(index),
        "first_execution": str(scored["execution"].min().date()), "last_execution": str(scored["execution"].max().date()),
        "train_exit_never_after_signal": bool(scored["last_train_exit"].le(scored["signal"]).all()),
        "min_eligible": int(scored.groupby("execution")["code"].size().min()),
        "conversion_adjusted_units_per_unit": event[3],
        "snapshot": str((CACHE / "snapshot.json").relative_to(ROOT)),
        "test_monthly_hgb_vs_ridge": paired_interval(base["hgb"], base["ridge"], config["holdout_start"]),
        "test_monthly_hgb_vs_equal": paired_interval(base["hgb"], base["equal_weight"], config["holdout_start"]),
        "walk_forward_monthly_hgb_vs_equal": paired_interval(base["hgb"], base["equal_weight"], config["evaluation_start"]),
        "test_monthly_ridge_vs_factor": paired_interval(base["ridge"], base["factor"], config["holdout_start"]),
        "test_monthly_ridge_vs_equal": paired_interval(base["ridge"], base["equal_weight"], config["holdout_start"]),
    }
    (OUTPUT / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    baseline = metrics[(metrics["bps_one_way"] == config["baseline_cost_bps"]) & metrics["case"].eq("buffer")]
    print(baseline.loc[:, ["model", "period", "total_return", "max_drawdown", "annual_gross_turnover"]].to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
