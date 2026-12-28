"""Apply the locked mid-cap quality blend to ETF holding ranks 51–100."""
import json

import pandas as pd

from download_fundamental_inputs import HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION, HOLDOUT_FINANCE, LARGE_CODES, MID_CODES, codes
from download_panel import CONFIG, ROOT
from fundamental_features import load_financials
from portfolio import simulate
from research_panel import conversion_parameters
from run_2027_daily_variants import smooth_signals
from run_factor_screen import SETTINGS
from run_fundamental_transfer import build_panel, midcap_bars
from run_research import paired_interval, performance
from run_session_factor_check import PERIODS
from trading_costs import TradingCosts


LABELS = {"core": "原平滑量价", "blend": "量价加三项财务质量", "equal": "同池等权"}
OUTPUT = ROOT / "reports/local/fundamental_holdout"
REPORT = ROOT / "reports/fundamental_holdout.md"


def evaluate(panel, bars, conversion, config, settings, mode):
    frame = panel.loc[panel["execution"].ge(settings["selection_start"])].copy()
    if frame["latest_notice"].gt(frame["cutoff"]).any():
        raise ValueError("A holdout statement passed its disclosure cutoff")
    covered = frame.groupby("execution")["available_factors"].apply(lambda counts: counts.eq(3).sum())
    if covered.ge(18).mean() < .85:
        raise ValueError("Insufficient coverage on the holdout names")
    raw_core, raw_blend = {}, {}
    for day, month in frame.groupby("execution"):
        ranked = month.set_index("code")
        raw_core[day] = ranked["core"]
        raw_blend[day] = (2 * ranked["core"] + ranked["blend"]) / 3
    baseline = smooth_signals(raw_core)
    schedules = {"core": baseline, "blend": smooth_signals(raw_blend), "equal": baseline}
    rows, curves = [], {}
    for scenario in ("base", "stress"):
        terms = settings["scenarios"][scenario]
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], terms["slippage_bps"])
        for name, schedule in schedules.items():
            daily, _ = simulate(bars, schedule, config, conversion, 0, initial_cash=terms["initial_cash"] / 2,
                                trading_costs=costs, equal_weight=name == "equal")
            curves[scenario, name] = daily
            for period, (start, end) in {**PERIODS, "全期": (settings["selection_start"], None)}.items():
                rows.append({"dates": mode, "scenario": scenario, "strategy": name, "period": period,
                             **performance(daily, start, end)})
    return rows, curves, covered


def main():
    holdout = set(codes(HOLDOUT_CODES))
    if holdout & (set(codes(MID_CODES)) | set(codes(LARGE_CODES))):
        raise ValueError("Holdout overlaps a development universe")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config.update(conversion=HOLDOUT_CONVERSION, minimum_weight_change=settings["minimum_weight_change"])
    bars, market = midcap_bars(HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION)
    action = conversion_parameters(config, bars, cache=HOLDOUT_CACHE)
    rows, paired, daily, coverage = [], [], [], []
    for mode, version_aware, age in (("公告日", False, 200), ("较晚日期", True, 550)):
        finance = load_financials(version_aware=version_aware, cache=HOLDOUT_FINANCE)
        panel = build_panel(bars, market, config, action, finance, max_age=age)
        result, curves, covered = evaluate(panel, bars, action, config, settings, mode)
        rows.extend(result)
        coverage.append(f"{mode}口径 {covered.median():.0f} 只")
        paired.append({"dates": mode, **paired_interval(curves["base", "blend"], curves["base", "core"], "2026-01-01")})
        daily.extend(frame.assign(dates=mode, scenario=cost, strategy=name) for (cost, name), frame in curves.items())
    results, intervals = pd.DataFrame(rows), pd.DataFrame(paired)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "metrics.csv", index=False)
    intervals.to_csv(OUTPUT / "paired.csv", index=False)
    pd.concat(daily).to_csv(OUTPUT / "daily.csv", index_label="date")
    table = "\n".join(f"| {r.dates} | {5 if r.scenario == 'base' else 15} | {r.period} | {LABELS[r.strategy]} | "
                      f"{r.total_return:.2%} | {r.max_drawdown:.2%} |" for r in results.itertuples())
    ranges = "\n".join(f"- {r.dates}口径平均月收益差为 {r.mean:+.2%}，95% 区间为 [{r.lower:+.2%}, {r.upper:+.2%}]。"
                       for r in intervals.itertuples())
    REPORT.write_text(f"""# 中盘财务组合在新股票池的复核

在查看这组收益前锁定规则。从南方中证 500 ETF 的 2019 年年报取持仓金额第 51 至 100 名，与已有两个股票池都无重合。以 10 万元独立账户比较原量价、同池等权、三分之二量价加三分之一财务质量三个组合。延用前 15 名保留、目标持有 10 只等规则。财务质量由现金质量、毛利质量、盈利改善三项平均构成。[基金年报持仓页](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510500_2019_n.pdf#page=149)

价格来自 BaoStock，财报采用同一东方财富 F10 接口。公告日期和较晚日期均留五个交易日。全套财务覆盖数的月度中位数为{'、'.join(coverage)}。中航机电的持仓按公告比例转换，中航电子新增股份自上市交易日起进入价格样本，之后按原规则积累价格因子窗口。[新增股份上市公告](https://static.cninfo.com.cn/finalpage/2023-04-14/1216405548.PDF#page=1)

| 财报日期 | 单边滑点（基点） | 区间 | 策略 | 累计净收益 | 最大回撤 |
| --- | ---: | --- | --- | ---: | ---: |
{table}

2026 截至 12 月 25 日。以下为单边 5 基点滑点、2026 年财务组合相对原量价的月度配对收益差，区间采用三个月区块重抽样。

{ranges}

这组股票来自同一只 ETF 的下一档持仓，对时间和市场环境仍有共享。运行 `python scripts/run_fundamental_holdout.py` 复现。
""", encoding="utf-8")
    print(results.loc[results["scenario"].eq("base") & results["period"].isin(["2026", "全期"]),
                      ["dates", "strategy", "period", "total_return", "max_drawdown"]].to_string(index=False))


if __name__ == "__main__":
    main()
