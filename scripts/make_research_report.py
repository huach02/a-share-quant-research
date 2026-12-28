"""Create the aggregate report and charts from the saved run."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from download_panel import CONFIG, ROOT
from run_research import OUTPUT

LABELS = {"factor": "Factor score", "ridge": "Ridge", "hgb": "Boosted trees", "equal_weight": "Equal weight"}
CHINESE = {"factor": "因子分数", "ridge": "岭回归", "hgb": "梯度提升树", "equal_weight": "同池等权"}
COLORS = {"factor": "#8175ad", "ridge": "#007e87", "hgb": "#ba4a32", "equal_weight": "#364056"}


def pct(value):
    return f"{value:.2%}"


def chart(daily, config, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#273244",
                         "xtick.color": "#344359", "ytick.color": "#344359"})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.6), sharex=True, height_ratios=[1.55, 1])
    fig.set_facecolor("#ffffff")
    holdout = pd.Timestamp(config["holdout_start"])
    for model, name in LABELS.items():
        values = daily[daily["model"].eq(model)].set_index("date")["nav"]
        axes[0].plot(values.index, values, label=name, color=COLORS[model], linewidth=1.8)
        axes[1].plot(values.index, values.div(values.cummax().clip(lower=1)).sub(1), color=COLORS[model], linewidth=1.5)
    for ax in axes:
        ax.grid(axis="y", color="#e6eaf0")
        ax.axvline(holdout, color="#929eae", linewidth=1, linestyle="--", zorder=0)
    axes[0].set_ylabel("Net value (start = 1)")
    axes[1].set_ylabel("Drawdown")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    fig.text(.09, .948, "Can nonlinear stock selection beat equal weight?", fontsize=18, weight="bold", color="#1f2938")
    fig.text(.09, .902, "Fixed 50-stock cohort · Monthly rebalancing · 25 bp per side · Test period starts Jan 2024",
             fontsize=9.8, color="#445269")
    fig.subplots_adjust(left=.09, right=.98, top=.855, bottom=.105, hspace=.13)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    checks = json.loads((OUTPUT / "checks.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUTPUT / "metrics.csv")
    ic = pd.read_csv(OUTPUT / "rank_ic.csv", parse_dates=["execution"])
    daily = pd.read_csv(OUTPUT / "daily.csv", parse_dates=["date"])
    eligible_ic = ic[ic["execution"].ge(pd.Timestamp(cfg["holdout_start"]))]
    test = metrics[metrics["period"].eq("test") & metrics["case"].eq("buffer")]
    base = metrics[metrics["bps_one_way"].eq(cfg["baseline_cost_bps"]) & metrics["case"].eq("buffer")]
    pick = lambda model, period: base[base["model"].eq(model) & base["period"].eq(period)].iloc[0]
    report = ROOT / "reports"
    chart(daily, cfg, report / "cross_section_performance.png")
    rows = []
    sensitivity = []
    for model in LABELS:
        dev, test_25, all_months = (pick(model, p) for p in ("development_check", "test", "walk_forward"))
        average_ic = eligible_ic[eligible_ic["model"].eq(model)]["ic"].mean()
        ic_text = f"{average_ic:.3f}" if pd.notna(average_ic) else "—"
        rows.append(f"| {CHINESE[model]} | {pct(dev.total_return)} | {pct(test_25.total_return)} | "
                    f"{pct(all_months.total_return)} | {pct(test_25.max_drawdown)} | {ic_text} |")
        line = test[test["model"].eq(model)].set_index("bps_one_way")["total_return"]
        sensitivity.append(f"| {CHINESE[model]} | " + " | ".join(pct(line[bps]) for bps in cfg["cost_bps_per_side"]) + " |")
    tree = pick("hgb", "test")
    no_buffer = metrics[(metrics["model"].eq("hgb")) & (metrics["period"].eq("test")) & metrics["case"].eq("no_buffer")].iloc[0]
    interval = checks["test_monthly_hgb_vs_equal"]
    text = f"""# A 股横截面选股研究报告

固定规则下，梯度提升树在 2024–2025 年净收益为 **{pct(tree.total_return)}**，同期同池等权为 **{pct(pick('equal_weight', 'test').total_return)}**。拉长到 2023–2025 年，树模型累计收益为 **{pct(pick('hgb', 'walk_forward').total_return)}**，同池等权为 **{pct(pick('equal_weight', 'walk_forward').total_return)}**。后段收益改善与较弱的整体排序表现同时存在，现有实验尚不足以支持稳定的模型增量。

![2023–2025年策略净值及回撤对比](cross_section_performance.png)

## 样本外结果

| 策略 | 2023 净收益 | 2024–2025 净收益 | 2023–2025 净收益 | 2024–2025 最大回撤 | 2024–2025 平均 Rank IC |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

基准费率为单边 25 bp。2024–2025 收益和回撤从 2023 年末净值重新归一，持仓继承自前段。Rank IC 采用月度收益和预测得分的秩相关，有可用退出价格的月份参与计算。月底以后的最终次标签需要 2026 年开盘数据，所以后段 Rank IC 共有 23 个月。

梯度提升树相对等权的后段平均月度超额为 **{pct(interval['mean'])}**。基于 {interval['months']} 个配对月份的 95% 区块自助区间为 **[{pct(interval['lower'])}, {pct(interval['upper'])}]**，跨过零。三种打分的后段平均 Rank IC 均小于零，提示收益可能受前部排名、组合约束和特定市场阶段影响。应再用独立股票池和新时段区分这些解释。

## 成本与调仓规则

| 策略 | 0 bp | 10 bp | 25 bp | 50 bp |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(sensitivity)}

上表为 2024–2025 年累计收益。在 25 bp 下，树模型开启缓冲的年化总换手从 **{no_buffer.annual_gross_turnover:.2f} 倍**降至 **{tree.annual_gross_turnover:.2f} 倍**，累计收益从 **{pct(no_buffer.total_return)}**变为 **{pct(tree.total_return)}**。总换手是买加卖按开盘组合净值归一后年化。缓冲既减少交易也改变持仓，收益差不能全部归因于节省成本。

## 数据与复现

股票池来自 2020-03-30 披露的 510300 基金年报前 50 大持仓，数据包括 2019–2025 年日线，正式打分自 2020 年 4 月末开始。样本外阶段最少有 {checks['min_eligible']} 只有完备特征的股票。历史成员海通证券在换股完成时转成存续股票，避免永久停牌后长期挂账。[基金年报](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510300_2019_n.pdf#page=58) · [上交所退市公告](https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250226_10773005.shtml)

研究依赖公开日线和比例成本假设。开盘跳空拦截是对成交约束的近似。结果适用于本历史大盘股队列。逐日行情、本地预测、成交记录和快照校验摘要由脚本生成，具体口径见 [实验设计](../docs/cross_section.md)。
"""
    (report / "research_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
