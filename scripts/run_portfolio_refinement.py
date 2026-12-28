"""Isolate financial data timing, selection, sizing, and market exposure."""
import json

import numpy as np
import pandas as pd

from additional_factors import market_residual
from download_fundamental_inputs import HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION, HOLDOUT_FINANCE
from download_panel import CONFIG, ROOT
from fundamental_features import FEATURES, financial_snapshot, load_financials
from portfolio import simulate
from research_panel import conversion_parameters, load_bars, rebalance_dates
from run_2027_daily_variants import smooth_signals
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_fundamental_transfer import DISCLOSURE_LAG, midcap_bars
from run_research import paired_interval, performance
from run_session_factor_check import PERIODS, schedules_at_close
from trading_costs import TradingCosts


OUTPUT = ROOT / "reports/local/portfolio_refinement"
REPORT = ROOT / "reports/portfolio_refinement.md"
CHART = REPORT.with_suffix(".png")
NAMES = {"core": "原量价等权", "gate": "财务只过滤新买入", "sizing": "持仓下行波动配权",
         "gate_sizing": "过滤加配权", "risk": "波动预算", "cash_control": "历史平均仓位",
         "lagged_risk": "滞后一月的波动预算", "residual": "普通残差趋势", "steady": "连续残差趋势"}
DATE_CASES = {"notice_200": "公告日·200天", "notice_550": "公告日·550天",
              "update_200": "较晚日期·200天", "update_550": "较晚日期·550天", "notice_lag": "公告日再等63个交易日·550天"}
COHORTS = {"large": "大盘", "mid": "原中盘", "third": "第三组"}
RANGES = {**PERIODS, "全期": ("2021-01-01", None)}


def risk_inputs(bars, market, calendar):
    close = pd.DataFrame({code: frame["close"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    downside = close.pct_change(fill_method=None).clip(upper=0).pow(2).rolling(63, min_periods=50).mean().pow(.5)
    median = downside.median(axis=1)
    capped = downside.clip(lower=median * .5, upper=median * 2, axis=0)
    preferred = (1 / capped).replace([np.inf, -np.inf], np.nan)

    recent = market.pct_change(fill_method=None).rolling(20).std()
    typical = recent.shift(1).rolling(252, min_periods=120).median()
    timed = (typical / recent).clip(.60, 1.0).fillna(1.0)
    monthly = pd.Series(timed.reindex(calendar["signal"]).to_numpy(), index=calendar["execution"])
    control = monthly.expanding().mean().shift(1).fillna(1.0)
    lagged = monthly.shift(1).fillna(1.0)
    sizing = {day: preferred.loc[signal] for signal, day in calendar.itertuples(index=False, name=None)}
    return sizing, monthly.to_dict(), control.to_dict(), lagged.to_dict()


def price_trends(bars, market, calendar, core):
    market_return = market.pct_change(fill_method=None)
    raw, capped, positive = {}, {}, {}
    for code, frame in bars.items():
        returns = frame["close"].where(frame["volume"].gt(0)).pct_change(fill_method=None)
        residual = market_residual(returns, market_return)
        cap = 2 * residual.shift(1).rolling(60, min_periods=48).std()
        bounded = residual.clip(-cap, cap).where(cap.gt(0))
        raw[code] = residual.rolling(100, min_periods=80).sum().shift(20)
        capped[code] = bounded.rolling(100, min_periods=80).sum().shift(20)
        positive[code] = np.sign(residual).where(cap.gt(0)).rolling(100, min_periods=80).mean().shift(20)
    raw, capped, positive = (pd.DataFrame(values) for values in (raw, capped, positive))
    normal, steady = {}, {}
    for day, scores in core.items():
        signal = calendar.at[day, "signal"]
        paths = pd.DataFrame({"raw": raw.loc[signal], "capped": capped.loc[signal], "sign": positive.loc[signal]})
        paths = paths.reindex(scores.index).dropna().rank(pct=True).sub(.5).reindex(scores.index).fillna(0)
        normal[day] = (2 * scores + paths["raw"]) / 3
        steady[day] = (2 * scores + (paths["capped"] + paths["sign"]) / 2) / 3
    return {"residual": smooth_signals(normal), "steady": smooth_signals(steady)}


def quality_rank(snapshot, cutoff, max_age):
    age = (cutoff - snapshot["report_date"]).dt.days
    observed = snapshot[FEATURES].where(age.le(max_age), axis=0)
    ranks = observed.rank(pct=True).sub(.5)
    ranks.loc[:, observed.count().lt(18)] = np.nan
    blended = ranks.fillna(0).mean(axis=1)
    complete = ranks.notna().all(axis=1)
    tercile = blended.where(complete).rank(pct=True)
    return blended, complete, tercile


def quality_inputs(core, market, calendar, tables):
    date_scores = {key: {} for key in DATE_CASES}
    entry, audit = {}, []
    for day, rankings in core.items():
        signal = calendar.at[day, "signal"]
        cutoff_index = market.index.get_loc(signal) - DISCLOSURE_LAG
        cutoff = market.index[cutoff_index]
        ranks = {}
        for mode, financials in tables.items():
            snap = financial_snapshot(rankings.index, financials, cutoff, max_age=550)
            if snap["last_notice"].gt(cutoff).any():
                raise ValueError(f"A report postdates its cutoff on {day.date()}")
            for age in (200, 550):
                key = f"{mode}_{age}"
                blended, complete, tercile = quality_rank(snap, cutoff, age)
                ranks[key] = tercile
                date_scores[key][day] = (2 * rankings + blended) / 3
                audit.append({"date": day, "case": key, "covered": int(complete.sum()), "names": len(rankings)})
        consistently_low = ranks["notice_200"].le(1 / 3) & ranks["update_550"].le(1 / 3)
        entry[day] = set(rankings.index[~consistently_low])
        audit[-1]["filtered_names"] = int(consistently_low.sum())
        delayed = market.index[cutoff_index - 63]
        delayed_snap = financial_snapshot(rankings.index, tables["notice"], delayed, max_age=550)
        if delayed_snap["last_notice"].gt(delayed).any():
            raise ValueError(f"A delayed report postdates its cutoff on {day.date()}")
        delayed_blend, complete, _ = quality_rank(delayed_snap, cutoff, 550)
        date_scores["notice_lag"][day] = (2 * rankings + delayed_blend) / 3
        audit.append({"date": day, "case": "notice_lag", "covered": int(complete.sum()), "names": len(rankings)})
    return {key: smooth_signals(scores) for key, scores in date_scores.items()}, entry, pd.DataFrame(audit)


def aggregate_accounts(accounts):
    navs = pd.concat([account["nav"] for account in accounts], axis=1)
    if navs.isna().any().any():
        raise ValueError("Daily calendars do not match across cohorts")
    nav = navs.sum(axis=1)
    opening = [account["nav"].iat[0] / (1 + account["return"].iat[0]) for account in accounts]
    prior = navs.shift(1)
    prior.iloc[0] = opening
    turnover = [(prior.iloc[:, i] * frame["gross_turnover"]) for i, frame in enumerate(accounts)]
    cash = [frame["nav"] * frame["cash_weight"] for frame in accounts]
    return pd.DataFrame({"nav": nav, "return": nav / prior.sum(axis=1) - 1,
                         "cash_weight": sum(cash) / nav, "gross_turnover": sum(turnover) / prior.sum(axis=1),
                         "fees": sum(frame["fees"] for frame in accounts),
                         "blocked_orders": sum(frame["blocked_orders"] for frame in accounts)})


def study(bars, market, conversion, tables, config, settings):
    all_days = rebalance_dates(market.index, "M")
    calendar = all_days.loc[all_days["execution"].ge("2020-05-01")]
    core = schedules_at_close(bars, market, config)["core"]
    base = smooth_signals(core)
    sizing, timed, control, lagged = risk_inputs(bars, market, calendar)
    dates_by_execution = calendar.set_index("execution")
    date_scores, eligible, dates = quality_inputs(core, market, dates_by_execution, tables)
    trends = price_trends(bars, market, dates_by_execution, core)
    variants = {"core": {}, "gate": {"entry_filter": eligible}, "sizing": {"sizing": sizing},
                "gate_sizing": {"entry_filter": eligible, "sizing": sizing}, "risk": {"exposure": timed},
                "cash_control": {"exposure": control}, "lagged_risk": {"exposure": lagged},
                "residual": {}, "steady": {}}
    runs = {}
    for case in ("base", "stress"):
        terms = settings["scenarios"][case]
        fees = TradingCosts(settings["commission_bps"], settings["minimum_commission"], terms["slippage_bps"])
        for rule, arguments in variants.items():
            runs[case, rule], _ = simulate(bars, trends.get(rule, base), config, conversion, 0, initial_cash=100_000,
                                          trading_costs=fees, **arguments)
        if case == "base":
            for rule, schedule in date_scores.items():
                runs[case, rule], _ = simulate(bars, schedule, config, conversion, 0, initial_cash=100_000,
                                              trading_costs=fees)
    return runs, dates


def prior_attribution():
    folder = ROOT / "reports/local/fundamental_transfer"
    original = pd.read_csv(folder / "allocation_daily.csv", parse_dates=["date"])
    sample = original.loc[original["scenario"].eq("base") & original["date"].dt.year.eq(2026)]
    monthly = np.log1p(sample.pivot(index="date", columns="strategy", values="return")).resample("ME").sum()
    effect = (monthly["both"] - monthly["reference"]).rename("log_excess")
    april_june = effect.loc["2026-04-01":"2026-06-30"].sum()
    cash = sample.groupby("strategy")["cash_weight"].mean()
    return effect, april_june, cash


def plot_comparison(effect, daily):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#293543", "text.color": "#293543", "axes.edgecolor": "#B0BAC9"})
    fig, (months, curves) = plt.subplots(2, 1, figsize=(10, 6.3), layout="constrained")
    colors = ["#178176" if 4 <= month <= 6 else "#71839A" for month in effect.index.month]
    months.bar(effect.index.month, effect.values, color=colors, width=.68)
    months.axhline(0, color="#697582", lw=.8)
    months.set(title="上一版双组合相对量价基准的月度对数收益差", xticks=range(1, 13), xlabel="2026 年月份")
    months.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for rule, color in (("core", "#657589"), ("sizing", "#178176"), ("steady", "#B9632A"), ("risk", "#71599B")):
        wealth = (1 + daily["base", rule]["return"]).cumprod()
        curves.plot(wealth.index, wealth, label=NAMES[rule], color=color, linewidth=1.45)
    curves.axvline(pd.Timestamp("2026-01-01"), lw=.9, linestyle="--", color="#ADB6C3")
    curves.set(title="本轮三组股票合并净值", ylabel="累计净值", xlim=(wealth.index[0], wealth.index[-1]),
               xlabel="2021 年 1 月至 2026 年 12 月 25 日")
    curves.legend(loc="upper left", frameon=False, ncols=2)
    for ax in (months, curves):
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
    fig.savefig(CHART, dpi=165, facecolor="white")
    plt.close(fig)


def outcome_table(subset):
    return "\n".join(f"| {r.strategy_label} | {r.period} | {r.total_return:.2%} | {r.annualized:.2%} | "
                     f"{r.max_drawdown:.2%} | {r.annual_gross_turnover:.2f} | {r.mean_cash:.2%} |"
                     for r in subset.itertuples())


def write_report(metrics, audit, effect, april_june, cash, intervals, daily):
    header = "| 规则 | 区间 | 累计净收益 | 年化净收益 | 最大回撤 | 年化双边换手（倍） | 平均现金 |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    main = metrics.loc[metrics["cohort"].eq("combined") & metrics["scenario"].eq("base") & metrics["strategy"].isin(NAMES)]
    stress = metrics.loc[metrics["cohort"].eq("combined") & metrics["scenario"].eq("stress") & metrics["period"].isin(["2026", "全期"])]
    clock_runs = metrics.loc[metrics["scenario"].eq("base") & metrics["cohort"].isin(COHORTS) &
                            metrics["strategy"].isin(["core", *DATE_CASES])]
    clock_returns = clock_runs.pivot(index=["cohort", "strategy"], columns="period", values="total_return")
    coverage = audit.assign(recent=pd.to_datetime(audit["date"]).dt.year.eq(2026))
    coverage = coverage.groupby(["cohort", "case", "recent"])["covered"].median().unstack().rename(
        columns={False: "prior", True: "recent"})
    clock_rows = []
    for cohort, label in COHORTS.items():
        for rule, name in {"core": NAMES["core"], **DATE_CASES}.items():
            result = clock_returns.loc[(cohort, rule), :]
            count = coverage.loc[(cohort, rule), :] if rule != "core" else None
            shown = f"{count.prior:g} | {count.recent:g}" if count is not None else "— | —"
            clock_rows.append(f"| {label} | {name} | {result['全期']:.2%} | {result['2026']:.2%} | {shown} |")
    clock_table = "\n".join(clock_rows)
    fold = metrics.loc[metrics["scenario"].eq("base") & metrics["period"].isin(["2026", "全期"]) &
                       metrics["cohort"].isin(COHORTS) & metrics["strategy"].isin(NAMES)]
    folds = "\n".join(f"| {COHORTS[r.cohort]} | {r.strategy_label} | {r.period} | {r.total_return:.2%} | {r.max_drawdown:.2%} |"
                      for r in fold.itertuples())
    uncertainty = "\n".join(f"| {NAMES[r.candidate]} | {NAMES[r.reference]} | {r.start} | {r.mean:+.2%} | [{r.lower:+.2%}, {r.upper:+.2%}] |"
                            for r in intervals.itertuples())
    fee_rows = "\n".join(f"| {NAMES[rule]} | {frame['fees'].sum():,.0f} | {frame.loc['2026-01-01':, 'fees'].sum():,.0f} |"
                         for (case, rule), frame in daily.items() if case == "base" and rule in NAMES)
    REPORT.write_text(f"""# A 股月频策略的归因与组合优化

沿用三组各 50 只历史初始股票、月底打分和月初调仓。合并对照由三个独立的 10 万元账户组成，资金随净值变化。分组和合并结果均从 2021 年开始，2026 截至 12 月 25 日。此前已查看三组历史结果，本轮各项均按探索性复核解读。

## 上一版的收益集中度

在上一版的两个子组合里，2026 新策略相对同期量价基准的对数收益差为 {effect.sum():+.2%}。4–6 月贡献 {april_june:+.2%}，其余月份合计 {effect.sum() - april_june:+.2%}。同期平均现金比例分别为 {cash['both']:.2%} 和 {cash['reference']:.2%}。对数收益便于按月份相加，这项拆解保持了各策略已经形成的持仓路径。[上一轮回测](fundamental_transfer.md)

![旧策略的月度归因和本轮组合净值](portfolio_refinement.png)

## 财报时间和新鲜度

分别组合公告日或较晚日期、报告期后 200 或 550 个日历日有效期。前四种情形均再等五个交易日，另用公告日总共延后 68 个交易日、有效期仍为 550 天做均匀滞后检验。各组原量价占三分之二、财务分占三分之一。表中覆盖数为各阶段内每月拥有三项分数的股票中位数，单项不足 18 只时该项取中性。较晚日期是 F10 的供应方更新时间压力情景，首次披露版本仍可能存在版本差异。[财务数据协议](../docs/fundamental_factor_protocol.md)

| 股票池 | 日期和有效期 | 全期净收益 | 2026 净收益 | 2021–2025 财务覆盖中位数 | 2026 财务覆盖中位数 |
| --- | --- | ---: | ---: | ---: | ---: |
{clock_table}

## 组合规则与结果

- **财务过滤。** 仅当一只股票在公告日 200 天口径和较晚日期 550 天口径下同时落在财务分底部三分之一，才降低新买入优先级。已有仓位和普通量价排序沿用原规则。覆盖不足或两套时间口径不一致时按原排序，优先名单不足时也按原排序补齐。
- **持仓配权。** 股票名单仍按量价分选择。在目标持仓内，一半权重等权分配，一半按近 63 个交易日下行波动的倒数分配。单股下行波动在同池中位数的 0.5 至 2 倍之间截尾。
- **波动预算。** 指数的近期 20 日波动高于过去 252 日的历史中位水平时，股票目标仓位降到两者的比值，最低六成，最高满仓。对照分别用过去调仓日目标仓位的累积平均、上个月的目标仓位。后者用于对比相似现金占比下的入场时机。成交成本、投资组合和仓位变动均在回测中计入。[风险预算的研究动机](https://www.nber.org/papers/w22208) · [实时样本外效果的复核](https://www.sciencedirect.com/science/article/pii/S0304405X2030132X)
- **连续残差趋势。** 先扣掉以前 60 日估计的市场收益贡献。对跳过最近 20 日后的 100 日残差做两项评分，一项累计截尾后的日残差，日幅度以此前 60 日残差波动的两倍为界，另一项计入上涨与下跌日的相对频率。两个排名等权后占总分三分之一。普通残差趋势对照直接累计残差，权重、窗口和缺失适用范围相同。[连续信息与动量的研究动机](https://www3.nd.edu/~zda/Frog.pdf)

### 三组汇总，单边 5 基点滑点

{header}
{outcome_table(main)}

### 三组汇总，单边 15 基点滑点

{header}
{outcome_table(stress)}

### 单组复核，单边 5 基点滑点

| 股票池 | 规则 | 区间 | 累计净收益 | 最大回撤 |
| --- | --- | --- | ---: | ---: |
{folds}

### 三组汇总的配对月收益差

采用基准成本和三个月区块重抽样。2023 年起观察跨阶段表现，2026 单列。区间未调整本轮的多项比较。

| 候选 | 对照 | 起始年 | 平均月收益差 | 95% 区间 |
| --- | --- | --- | ---: | ---: |
{uncertainty}

| 规则 | 全期模拟费用（元） | 2026 模拟费用（元） |
| --- | ---: | ---: |
{fee_rows}

用 `python scripts/run_portfolio_refinement.py` 复现。CSV 保存在 `reports/local/portfolio_refinement/`。合并换手按前收资产比例近似加权。成交沿用日线开盘价、跳空过滤及可分割持仓，费用含模拟滑点，现金收益取零。
""", encoding="utf-8")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    large, _ = load_bars(config)
    large_event = conversion_parameters(config, large)
    large, large_index = extend_quotes(large, large_event[0])
    mid, mid_index = midcap_bars()
    third, third_index = midcap_bars(HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION)
    third_event = conversion_parameters({"conversion": HOLDOUT_CONVERSION}, third, cache=HOLDOUT_CACHE)
    primary = {mode: load_financials(version_aware=mode == "update") for mode in ("notice", "update")}
    additional = {mode: load_financials(version_aware=mode == "update", cache=HOLDOUT_FINANCE) for mode in ("notice", "update")}
    inputs = {"large": (large, large_index, large_event, primary), "mid": (mid, mid_index, None, primary),
              "third": (third, third_index, third_event, additional)}
    runs, audits = {}, []
    for cohort, (bars, market, conversion, tables) in inputs.items():
        runs[cohort], audit = study(bars, market, conversion, tables, config, settings)
        audits.append(audit.assign(cohort=cohort))
        print(f"Completed {cohort}", flush=True)
    runs["combined"] = {key: aggregate_accounts([runs[cohort][key] for cohort in COHORTS]) for key in runs["large"]}
    names = {**NAMES, **DATE_CASES}
    metrics = pd.DataFrame({"cohort": cohort, "scenario": case, "strategy": rule, "strategy_label": names[rule],
                            "period": period, **performance(frame, start, end)}
                           for cohort, run in runs.items() for (case, rule), frame in run.items()
                           for period, (start, end) in RANGES.items())
    joined = runs["combined"]
    comparisons = [(rule, "core") for rule in NAMES if rule != "core"]
    comparisons += [("risk", "cash_control"), ("risk", "lagged_risk"), ("gate_sizing", "sizing"), ("steady", "residual")]
    intervals = pd.DataFrame({"candidate": rule, "reference": reference, "start": year,
                              **paired_interval(joined["base", rule], joined["base", reference], f"{year}-01-01")}
                             for rule, reference in comparisons for year in (2023, 2026))
    effect, april_june, cash = prior_attribution()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    intervals.to_csv(OUTPUT / "paired.csv", index=False)
    effect.to_csv(OUTPUT / "prior_monthly_attribution.csv", index_label="date")
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(OUTPUT / "dates.csv", index=False)
    pd.concat([frame.assign(cohort=cohort, scenario=case, strategy=rule)
               for cohort, run in runs.items() for (case, rule), frame in run.items()]).to_csv(OUTPUT / "daily.csv", index_label="date")
    plot_comparison(effect, joined)
    write_report(metrics, audit, effect, april_june, cash, intervals, joined)
    headline = metrics.loc[metrics["cohort"].eq("combined") & metrics["period"].isin(["2026", "全期"]) & metrics["strategy"].isin(NAMES)]
    print(headline[["scenario", "strategy", "period", "total_return", "max_drawdown", "mean_cash"]].to_string(index=False))


if __name__ == "__main__":
    main()
