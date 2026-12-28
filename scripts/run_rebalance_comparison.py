"""Compare two rebalance calendars using the original cross-sectional factor."""
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import (
    conversion_parameters,
    factor_scores,
    load_bars,
    make_features,
    ranked_features,
    rebalance_dates,
)
from run_research import paired_interval, performance


OUTPUT = ROOT / "reports/local/rebalance_comparison"
REPORT = ROOT / "reports/rebalance_comparison.md"
CHART = REPORT.with_suffix(".png")
LABELS = {"monthly": "月频因子", "weekly": "周频因子", "equal_weight": "同池月频等权"}


def comparison_dates(calendar, config):
    start = pd.Timestamp(config["evaluation_start"])
    signal_start = pd.Timestamp(config["signal_start"])
    monthly = rebalance_dates(calendar, "M")
    monthly = monthly.loc[monthly["execution"].ge(start) & monthly["signal"].ge(signal_start)]
    if monthly.empty:
        raise ValueError("No monthly rebalance in the evaluation window")
    weekly = rebalance_dates(calendar, "W-SUN")
    weekly = weekly.loc[weekly["execution"].gt(monthly.iloc[0]["execution"])]
    # Both portfolios start with the same signal and capital, even midweek.
    weekly = pd.concat([monthly.iloc[:1], weekly], ignore_index=True)
    return {"monthly": monthly, "weekly": weekly}


def write_chart(daily, cost, holdout):
    colors = {"monthly": "#275691", "weekly": "#a44b2c", "equal_weight": "#68717b"}
    labels = {"monthly": "Monthly factor", "weekly": "Weekly factor", "equal_weight": "Monthly equal weight"}
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for name, frame in daily.items():
        ax.plot(frame.index, frame["nav"], label=labels[name], color=colors[name], linewidth=1.6)
    ax.axvline(pd.Timestamp(holdout), color="#a9adb3", linewidth=1, linestyle="--")
    ax.set(title=f"A-share rebalance comparison  |  {cost} bp one-way", ylabel="Net asset value")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7eaed")
    ax.legend(frameon=False)
    fig.savefig(CHART, dpi=180, facecolor="white")
    plt.close(fig)


def write_report(metrics, daily, periods, config):
    cost = config["baseline_cost_bps"]
    summary = metrics.loc[metrics["bps_one_way"].eq(cost)]
    table = []
    for name in periods:
        period = summary.loc[summary["period"].eq(name)].set_index("strategy")
        benchmark = period.loc["equal_weight", "total_return"]
        for strategy, label in LABELS.items():
            row = period.loc[strategy]
            excess = "—" if strategy == "equal_weight" else f"{(row.total_return - benchmark) * 100:+.2f}"
            table.append(f"| {name} | {label} | {int(row.rebalances)} | {row.total_return:.2%} | "
                         f"{excess} | {row.max_drawdown:.2%} | {row.annual_gross_turnover:.2f} |")

    sensitivity = []
    for period in ("全段", "后段"):
        for fee in config["cost_bps_per_side"]:
            rows = metrics.loc[metrics["period"].eq(period) & metrics["bps_one_way"].eq(fee)]
            returns = rows.set_index("strategy")["total_return"]
            monthly, weekly = returns["monthly"], returns["weekly"]
            sensitivity.append(f"| {period} | {fee} | {monthly:.2%} | {weekly:.2%} | {(weekly - monthly) * 100:+.2f} |")

    net = summary.set_index(["period", "strategy"])["total_return"]
    full_diff = (net["全段", "weekly"] - net["全段", "monthly"]) * 100
    later_diff = (net["后段", "weekly"] - net["后段", "monthly"]) * 100
    interval = paired_interval(daily["weekly"], daily["monthly"], config["holdout_start"])
    first = daily["monthly"].index[0].date()
    last = daily["monthly"].index[-1].date()
    performance_rows = "\n".join(table)
    sensitivity_rows = "\n".join(sensitivity)
    REPORT.write_text(f"""# A 股因子选股的月频与周频对照

单边成本为 {cost} 个基点时，周频相对月频的累计净收益差为全段 **{full_diff:+.2f} 个百分点**、后段 **{later_diff:+.2f} 个百分点**。完整比较覆盖 {first} 至 {last}。

![月频、周频和同池等权基准的净值对比](rebalance_comparison.png)

## 实验设定

两种策略共用历史披露确定的股票池、原量价因子、等权持有 {config['target_names']} 只的目标、前 {config['retain_rank']} 名持仓缓冲和原成交模拟。首次调仓使用同一交易日和同一信号。之后按月或按自然周最后一个交易日的收盘信息打分，在下一交易期开盘尝试调仓。对照基准在相同日期区间按月等权持有当时特征齐全的同池股票。

前段为 {config['evaluation_start']} 至 {config['holdout_start']} 前，后段从 {config['holdout_start']} 开始。后段净值从前段期末归一，延续原有持仓。年化双边换手将买入与卖出金额相加，再按每日开盘净值归一并年化。超额为策略与同池月频等权的累计净收益差。

## 基准成本下的表现

| 区间 | 策略 | 计划调仓次数 | 累计净收益 | 超额（百分点） | 最大回撤 | 年化双边换手（倍） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{performance_rows}

## 费率敏感性

| 区间 | 单边费率（基点） | 月频净收益 | 周频净收益 | 周频减月频（百分点） |
| --- | ---: | ---: | ---: | ---: |
{sensitivity_rows}

后段共 {interval['months']} 个配对月份。周频相对月频的平均月度净收益差为 **{interval['mean']:+.2%}**，以三个月循环区块重抽样得到的 95% 区间为 **[{interval['lower']:+.2%}, {interval['upper']:+.2%}]**。

本实验衡量原量价因子提高调仓频率后的表现。日线开盘价、跳空拦截和比例费率仍是成交近似。结论适用于本股票池和已有样本，尤其是后段仅有 {interval['months']} 个月，适合用作后续独立样本检验的参考。

从项目根目录运行 `python scripts/run_rebalance_comparison.py`。逐日净值、模拟成交、调仓日历和指标表写入 `reports/local/rebalance_comparison/`。
""", encoding="utf-8")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    bars, index_close = load_bars(config)
    conversion = conversion_parameters(config, bars)
    dates = comparison_dates(index_close.index, config)
    features = make_features(bars, index_close)
    scores = {
        execution: factor_scores(ranked_features(features, signal))
        for signal, execution in pd.concat(dates.values()).drop_duplicates().itertuples(index=False, name=None)
    }
    schedules = {name: {day: scores[day] for day in table["execution"]} for name, table in dates.items()}
    schedules["equal_weight"] = schedules["monthly"]
    periods = {
        "全段": (config["evaluation_start"], None),
        "前段": (config["evaluation_start"], config["holdout_start"]),
        "后段": (config["holdout_start"], None),
    }
    results, daily, trades = [], {}, []
    baseline_cost = config["baseline_cost_bps"]
    for name, schedule in schedules.items():
        execution = pd.DatetimeIndex(schedule)
        for bps in config["cost_bps_per_side"]:
            frame, fills = simulate(bars, schedule, config, conversion, bps, equal_weight=name == "equal_weight")
            for label, (start, end) in periods.items():
                count = execution[execution >= pd.Timestamp(start)]
                if end is not None:
                    count = count[count < pd.Timestamp(end)]
                results.append({"strategy": name, "period": label, "bps_one_way": bps,
                                "rebalances": len(count), **performance(frame, start, end)})
            if bps == baseline_cost:
                daily[name] = frame
                trades.append(fills.assign(strategy=name))

    metrics = pd.DataFrame(results)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.concat([frame.assign(strategy=name) for name, frame in daily.items()]).to_csv(OUTPUT / "daily.csv", index_label="date")
    pd.concat(trades, ignore_index=True).to_csv(OUTPUT / "fills.csv", index=False)
    pd.concat([table.assign(strategy=name) for name, table in dates.items()]).to_csv(OUTPUT / "schedule.csv", index=False)
    write_chart(daily, baseline_cost, config["holdout_start"])
    write_report(metrics, daily, periods, config)
    print(metrics.loc[metrics["bps_one_way"].eq(baseline_cost),
                      ["strategy", "period", "rebalances", "total_return", "max_drawdown", "annual_gross_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
