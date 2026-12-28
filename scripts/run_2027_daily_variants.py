"""Compare frozen turnover and risk controls at the same monthly frequency."""
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, load_bars
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_rebalance_comparison import comparison_dates
from run_research import paired_interval, performance
from run_session_factor_check import PERIODS, schedules_at_close
from trading_costs import TradingCosts


REPORT = ROOT / "reports/strategy_2027_turnover.md"
OUTPUT = ROOT / "reports/local/strategy_2027_turnover"
CHART = REPORT.with_suffix(".png")
LABELS = {"core": "原月频量价", "retain_20": "保留区间扩至前20", "band_1": "最小调仓差额1%",
          "smooth": "两期排名平滑", "risk": "高波动且弱势时持有75%股票", "equal": "同池月频等权"}


def smooth_signals(schedules):
    result = {}
    previous = None
    for execution, current in schedules.items():
        prior = current if previous is None else previous.reindex(current.index).fillna(current)
        result[execution] = (2 * current + prior) / 3
        previous = current
    return result


def cash_overlay(index, config):
    volatility = index.pct_change().rolling(20).std()
    volatility_alert = volatility.gt(volatility.shift().rolling(252).quantile(.8))
    weak_trend = index.lt(index.rolling(120).mean())
    risk_off = volatility_alert & weak_trend
    dates = comparison_dates(index.index, config)["monthly"]
    return {execution: .75 for signal, execution in dates.itertuples(index=False, name=None) if risk_off.at[signal]}


def write_chart(legs, starting_cash):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout="constrained")
    labeled = {"core": ("Original signal", "#315c8e"), "smooth": ("Smoothed monthly ranks", "#b55437"),
               "equal": ("Monthly equal weight", "#707981")}
    for name, (label, color) in labeled.items():
        data = legs[name]
        axes[0].plot(data.index, data["nav"] / starting_cash, label=label, color=color)
        axes[1].plot(data.index, data["gross_turnover"].cumsum(), color=color)
    axes[0].set(title="Original and smoothed monthly strategies (2021–2026)", ylabel="Net asset value")
    axes[0].legend(frameon=False)
    axes[1].set(ylabel="Cumulative two-way turnover (x)")
    for ax in axes:
        ax.axvline(pd.Timestamp("2026-01-01"), color="#abb0b4", linestyle="--", linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e9ebee")
    fig.savefig(CHART, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    bars, _ = load_bars(config)
    conversion = conversion_parameters(config, bars)
    bars, index = extend_quotes(bars, conversion[0])
    core = schedules_at_close(bars, index, config)["core"]
    variants = {"core": (core, config, None), "retain_20": (core, {**config, "retain_rank": 20}, None),
                "band_1": (core, {**config, "minimum_weight_change": .01}, None),
                "smooth": (smooth_signals(core), config, None), "risk": (core, config, cash_overlay(index, config)),
                "equal": (core, config, None)}
    rows, base = [], {}
    for scenario, assumptions in settings["scenarios"].items():
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], assumptions["slippage_bps"])
        compared = variants if scenario in ("base", "stress") else {key: variants[key] for key in ("core", "smooth")}
        for name, (schedule, rules, exposure) in compared.items():
            daily, _ = simulate(bars, schedule, rules, conversion, 0, trading_costs=costs,
                                initial_cash=assumptions["initial_cash"], equal_weight=name == "equal", exposure=exposure)
            if scenario == "base" and name in ("core", "smooth", "equal"):
                base[name] = daily
            for period, (start, end) in PERIODS.items():
                rows.append({"scenario": scenario, "strategy": name, "period": period, **performance(daily, start, end)})
    results = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.concat([frame.assign(strategy=name) for name, frame in base.items()]).to_csv(OUTPUT / "daily.csv", index_label="date")
    write_chart(base, settings["scenarios"]["base"]["initial_cash"])
    table = "\n".join(f"| {r.scenario} | {r.period} | {LABELS[r.strategy]} | {r.total_return:.2%} | {r.max_drawdown:.2%} | "
                      f"{r.annual_gross_turnover:.2f} |" for r in results.itertuples())
    interval = paired_interval(base["smooth"], base["core"], "2026-01-01")
    REPORT.write_text(f"""# 2027 候选第一轮：换手与仓位规则

以已复核的月频量价组合作为对照。固定原历史股票池、调仓日期、初始资金和成本参数，逐项测试前 20 名持仓保留、调仓差额阈值由 0.5% 提至 1%、本月与上月分数按三分之二和三分之一平滑，以及波动高且趋势弱时持有 75% 股票。趋势条件为信号日指数收盘低于 120 日均线，波动条件为 20 日波动率高于此前 252 日的 80 分位。现金收益在模型中取零。设置固定后回跑旧时段，2026 年为额外历史对照。

![净值与累计双边换手](strategy_2027_turnover.png)

| 情景 | 区间 | 规则 | 净收益 | 最大回撤 | 年化双边换手（倍） |
| --- | --- | --- | ---: | ---: | ---: |
{table}

2026 年基准情景的 {interval['months']} 个配对月份中，平滑策略相对原量价策略的月均净收益差为 {interval['mean']:+.2%}，三个月区块重抽样的 95% 区间为 [{interval['lower']:+.2%}, {interval['upper']:+.2%}]。区间用于描述有限月份下的不确定性。

`base` 和 `stress` 初始资金均为 20 万元，单边滑点分别为 5 和 15 个基点。`small` 和 `large` 分别为 5 万和 100 万元，单边滑点为 5 个基点，用来比较原量价和平滑方案对最低佣金的敏感性。交易税费按[原成本模型](frequency_factor_screen.md)处理。复现命令 `python scripts/run_2027_daily_variants.py`。
""", encoding="utf-8")
    print(results.loc[results["scenario"].eq("base"), ["strategy", "period", "total_return", "max_drawdown", "annual_gross_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
