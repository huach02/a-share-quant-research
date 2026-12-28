"""Compare equal initial capital in two separate, cash-constrained sleeves."""
import pandas as pd

from run_research import paired_interval, performance


PORTFOLIOS = {
    "reference": ("双组合均用原量价", "core", "core"),
    "large_only": ("只改大盘规则", "trend_gate", "core"),
    "mid_only": ("只改中盘规则", "core", "blend"),
    "both": ("双组合同时改进", "trend_gate", "blend"),
}


def combine_accounts(large, mid):
    if not large.index.equals(mid.index):
        raise ValueError("Sleeve calendars differ")
    nav = large["nav"] + mid["nav"]
    opening_capital = large["nav"].iat[0] / (1 + large["return"].iat[0])
    opening_capital += mid["nav"].iat[0] / (1 + mid["return"].iat[0])
    prior_nav = nav.shift(1, fill_value=opening_capital)
    prior_large = large["nav"].shift(1, fill_value=opening_capital / 2)
    turnover = large["gross_turnover"] * prior_large + mid["gross_turnover"] * (prior_nav - prior_large)
    cash = large["nav"] * large["cash_weight"] + mid["nav"] * mid["cash_weight"]
    return pd.DataFrame({"nav": nav, "return": nav / prior_nav - 1, "gross_turnover": turnover / prior_nav,
                         "cash_weight": cash / nav, "blocked_orders": large["blocked_orders"] + mid["blocked_orders"]})


def combined_returns(sleeves, periods):
    rows, curves = [], {}
    for cost in ("base", "stress"):
        for model, (_, large, mid) in PORTFOLIOS.items():
            daily = combine_accounts(sleeves["large"][cost, large], sleeves["mid"][cost, mid])
            curves[cost, model] = daily
            for period, (start, end) in {**periods, "全期": ("2021-01-01", None)}.items():
                rows.append({"scenario": cost, "strategy": model, "period": period,
                             **performance(daily, start, end)})
    return pd.DataFrame(rows), curves


def write_allocation(allocations, output, report):
    summary, curves = allocations
    summary.to_csv(output / "allocation.csv", index=False)
    pd.concat([daily.assign(scenario=cost, strategy=model) for (cost, model), daily in curves.items()]).to_csv(
        output / "allocation_daily.csv", index_label="date")
    table = "\n".join(f"| {r.scenario} | {PORTFOLIOS[r.strategy][0]} | {r.period} | {r.total_return:.2%} | "
                      f"{r.annualized:.2%} | {r.max_drawdown:.2%} |" for r in summary.itertuples())
    effect = paired_interval(curves["base", "both"], curves["base", "reference"], "2026-01-01")
    with report.open("a", encoding="utf-8") as file:
        file.write(f"""
## 大盘与中盘合并的探索性检验

两个子组合各以 10 万元开始，独立选股及计费。收益并入总净值，之后不在子组合之间划拨资金，权重随净值自然变化。大盘规则在指数低于 200 日均线时加入财务排名，中盘规则始终加入三项财务排名。两组各换一条规则，以观察增量来自哪里。

| 滑点情景 | 子组合规则 | 区间 | 累计净收益 | 年化净收益 | 最大回撤 |
| --- | --- | --- | ---: | ---: | ---: |
{table}

2026 年双组合同时改进相对双量价基准的平均月收益差为 {effect['mean']:+.2%}，三个月区块重抽样的 95% 区间为 [{effect['lower']:+.2%}, {effect['upper']:+.2%}]。组合是在检查历史分池结果后提出，应按探索性策略解读。
""")


def plot_allocation(allocations, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    _, curves = allocations
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#2D3848", "text.color": "#2D3848", "axes.edgecolor": "#B0BAC9"})
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, layout="constrained")
    for model, color in (("reference", "#67778C"), ("both", "#0C796F")):
        series = curves["base", model]["return"].add(1).cumprod()
        axes[0].plot(series.index, series, color=color, linewidth=1.8, label=PORTFOLIOS[model][0])
        peak = series.cummax().clip(lower=1)
        axes[1].plot(series.index, series / peak - 1, color=color, linewidth=1.5)
    for ax in axes:
        ax.grid(axis="y", alpha=.23)
        ax.margins(x=.01)
        ax.axvline(pd.Timestamp("2026-01-01"), color="#A4ADB8", lw=.9, linestyle="--")
    axes[0].set_title("大盘与中盘双组合回测", loc="left", fontsize=17, pad=12, fontweight="bold")
    axes[0].set_ylabel("累计净值")
    axes[0].legend(frameon=False, loc="upper left")
    axes[1].set_ylabel("回撤")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set_xlabel("2021 年至 2026 年 12 月 25 日  ·  各组初始 10 万元  ·  单边滑点 5 个基点")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
