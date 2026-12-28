"""Evaluate dated fundamental factors in a development and transfer cohort."""
from argparse import ArgumentParser
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from download_fundamental_inputs import END, MID_CACHE, MID_CODES, codes
from download_panel import CONFIG, ROOT
from fundamental_allocation import combined_returns, plot_allocation, write_allocation
from fundamental_features import EXTRA_FEATURES, FEATURES, financial_snapshot, load_financials
from portfolio import simulate
from research_panel import conversion_parameters, load_bars, rebalance_dates
from run_2027_daily_variants import smooth_signals
from run_factor_forward_check import extend_quotes, read_quotes
from run_factor_screen import SETTINGS
from run_research import paired_interval, performance
from run_session_factor_check import PERIODS, schedules_at_close
from trading_costs import TradingCosts


REPORT = ROOT / "reports/fundamental_transfer.md"
OUTPUT = ROOT / "reports/local/fundamental_transfer"
LABELS = {"core": "原平滑量价", "cash": "现金质量", "gross": "毛利质量", "earnings": "盈利改善",
          "blend": "三项财务组合", "ridge": "滚动岭回归", "equal": "同池等权",
          "cash_persistence": "现金流持续性", "sue": "标准化盈利改善", "cash_investment": "现金质量与低扩张",
          "trend_gate": "趋势条件下的财务组合"}
PRIMARY = [*FEATURES, "blend", "ridge"]
EXTENSIONS = ["cash_persistence", "sue", "cash_investment"]
MIN_HISTORY = 12
DISCLOSURE_LAG = 5


def midcap_bars(cache=MID_CACHE, cohort=MID_CODES, event=None):
    hashes = json.loads((cache / "snapshot.json").read_text(encoding="utf-8"))
    for filename, expected in hashes.items():
        if sha256((cache / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Mid-cap data changed: {filename}")
    market = read_quotes(cache / "sh000905_raw.csv")["close"]
    if market.index[-1] != pd.Timestamp(END) or not market.index.is_unique or not market.index.is_monotonic_increasing:
        raise ValueError("Incomplete or invalid mid-cap calendar")
    bars = {}
    members = codes(cohort)
    former = event["from"] if event else None
    if event:
        members.append(event["to"])
    for code in members:
        prefix = "sh" if code.startswith("6") else "sz"
        prices = read_quotes(cache / f"{prefix}{code}_hfq.csv")
        if (code != former and prices.index[-1] < market.index[-20]) or len(prices.index.difference(market.index)):
            raise ValueError(f"Validate termination or missing prices for {code}: {prices.index[-1].date()}")
        bars[code] = prices.reindex(market.index)
    if event:
        available = pd.Timestamp(event["date"])
        bars[event["to"]].loc[market.index < available] = np.nan
    return bars, market


def build_panel(bars, market, config, conversion, finance, max_age=200):
    history = {**config, "evaluation_start": "2020-05-01"}
    core = schedules_at_close(bars, market, history)["core"]
    trading = market.index
    weak_trend = market.lt(market.rolling(200).mean())
    dates = rebalance_dates(trading, "M").set_index("execution")
    first_open = pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    frames = []
    executions = list(core)
    for i, (execution, ranks) in enumerate(core.items()):
        signal = dates.at[execution, "signal"]
        cutoff = trading[trading.get_loc(signal) - DISCLOSURE_LAG]
        fundamentals = financial_snapshot(ranks.index, finance, cutoff, max_age)
        financial_columns = [*FEATURES, *EXTRA_FEATURES]
        observed = fundamentals[financial_columns].count()
        normalized = fundamentals[financial_columns].rank(pct=True).sub(.5)
        normalized.loc[:, observed.lt(18)] = np.nan
        normalized["cash_investment"] = (normalized["cash"] + normalized["asset_discipline"]) / 2
        normalized = normalized.assign(**{f"has_{name}": normalized[name].notna() for name in EXTENSIONS}).fillna(0.0)
        normalized = normalized.assign(core=ranks, blend=normalized[FEATURES].mean(axis=1), execution=execution,
                                       signal=signal, cutoff=cutoff, latest_notice=fundamentals["last_notice"],
                                       available_factors=fundamentals[FEATURES].notna().sum(axis=1), exit=pd.NaT,
                                       target=np.nan, weak_trend=weak_trend.at[signal])
        if i + 1 < len(executions):
            exit_day = executions[i + 1]
            exit_prices = first_open.loc[exit_day].copy()
            if conversion is not None:
                old, new, conversion_day, ratio = conversion
                if execution < conversion_day <= exit_day:
                    exit_prices.loc[old] = exit_prices.loc[new] * ratio
            outcome = exit_prices.div(first_open.loc[execution]).sub(1).reindex(ranks.index)
            normalized["exit"] = exit_day
            normalized["target"] = outcome - outcome.mean()
        frames.append(normalized.rename_axis("code").reset_index())
    return pd.concat(frames, ignore_index=True)


def train_month(training, signal):
    ready = training.loc[training["exit"].le(signal) & training["target"].notna()]
    if ready["execution"].nunique() < MIN_HISTORY:
        return None, pd.NaT
    fields = ["core", *FEATURES]
    model = Ridge(alpha=16.0)
    model.fit(ready[fields], ready["target"])
    return model, ready["exit"].max()


def strategy_schedules(panel, start):
    strategies = {name: {} for name in LABELS}
    audits = []
    start = pd.Timestamp(start)
    for day, month in panel.groupby("execution", sort=True):
        if day < start:
            continue
        signal = month["signal"].iat[0]
        month = month.set_index("code")
        core = month["core"]
        strategies["core"][day] = core
        strategies["equal"][day] = core
        for name in (*FEATURES, "blend", *EXTENSIONS):
            strategies[name][day] = (2 * core + month[name]) / 3
        strategies["trend_gate"][day] = strategies["blend"][day] if month["weak_trend"].iat[0] else core
        model, train_end = train_month(panel, signal)
        if model is None:
            strategies["ridge"][day] = core
        else:
            raw = model.predict(month[["core", *FEATURES]])
            predicted = pd.Series(raw, index=core.index).rank(pct=True).sub(.5)
            strategies["ridge"][day] = (2 * core + predicted) / 3
        audits.append({"execution": day, "signal": signal, "cutoff": month["cutoff"].iat[0],
                       "latest_notice": month["latest_notice"].max(), "last_training_exit": train_end,
                       "stocks": len(month), "finance_covered": int(month["available_factors"].eq(3).sum()),
                       "weak_trend": bool(month["weak_trend"].iat[0]),
                       **{f"covered_{name}": int(month[f"has_{name}"].sum()) for name in EXTENSIONS}})
    return {name: smooth_signals(orders) for name, orders in strategies.items()}, pd.DataFrame(audits)


def factor_ic(panel, cohort):
    rows = []
    for date, month in panel.groupby("execution"):
        complete = month["available_factors"].eq(3)
        for name in ("core", *FEATURES, "blend", *EXTENSIONS):
            usable = complete & month[f"has_{name}"] if name in EXTENSIONS else complete
            eligible = month.loc[usable].dropna(subset=["target"])
            if len(eligible) < 18:
                continue
            value = eligible[name].rank().corr(eligible["target"].rank())
            if np.isfinite(value):
                rows.append({"cohort": cohort, "execution": date, "factor": name, "rank_ic": value, "names": len(eligible)})
    return rows


def study(cohort, bars, index, conversion, finance, settings, config, max_age=200):
    panel = build_panel(bars, index, config, conversion, finance, max_age)
    with threadpool_limits(2):
        strategies, audit = strategy_schedules(panel, settings["selection_start"])
    if not audit["latest_notice"].dropna().le(audit.loc[audit["latest_notice"].notna(), "cutoff"]).all():
        raise ValueError("A financial statement passed its disclosure cutoff")
    if not audit["last_training_exit"].dropna().le(audit.loc[audit["last_training_exit"].notna(), "signal"]).all():
        raise ValueError("A training label ended after the ranking date")
    coverage = audit["finance_covered"].ge(18).mean()
    if coverage < .85:
        raise ValueError(f"Only {coverage:.1%} of months have usable financial factors in {cohort}")
    rows, base_daily, sleeve_daily = [], {}, {}
    sleeve_candidates = {"core", "trend_gate" if cohort == "large" else "blend"}
    for scenario in ("base", "stress"):
        terms = settings["scenarios"][scenario]
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], terms["slippage_bps"])
        for name, schedule in strategies.items():
            daily, _ = simulate(bars, schedule, config, conversion, 0, initial_cash=terms["initial_cash"],
                                trading_costs=costs, equal_weight=name == "equal")
            if scenario == "base":
                base_daily[name] = daily
            if name in sleeve_candidates:
                sleeve_daily[scenario, name], _ = simulate(bars, schedule, config, conversion, 0,
                                                           initial_cash=terms["initial_cash"] / 2, trading_costs=costs)
            for period, (start, end) in PERIODS.items():
                rows.append({"cohort": cohort, "scenario": scenario, "strategy": name, "period": period,
                             **performance(daily, start, end)})
    intervals = [{"cohort": cohort, "strategy": name, **paired_interval(daily, base_daily["core"], "2026-01-01")}
                 for name, daily in base_daily.items() if name not in ("core", "equal")]
    return rows, audit.assign(cohort=cohort), factor_ic(panel, cohort), intervals, base_daily, sleeve_daily


def write_report(results, audits, intervals, ic, report, output, args, config):
    primary = results.loc[results["scenario"].eq("base")]
    development = primary.loc[primary["cohort"].eq("large") & primary["period"].eq("2021–2022") &
                              primary["strategy"].isin(PRIMARY)]
    winner = development.sort_values("total_return", ascending=False)["strategy"].iat[0]
    indexed = primary.set_index(["cohort", "period", "strategy"])
    table = []
    for cohort, cohort_name in (("large", "大盘"), ("mid", "中盘")):
        for model, label in LABELS.items():
            one, two, three = [indexed.loc[(cohort, period, model)] for period in PERIODS]
            table.append(f"| {cohort_name} | {label} | {one.total_return:.2%} | {two.total_return:.2%} | "
                         f"{three.total_return:.2%} | {three.max_drawdown:.2%} | {three.annual_gross_turnover:.2f} |")
    outcome = "\n".join(table)
    uncertainty = "\n".join(f"| {r.cohort} | {LABELS[r.strategy]} | {r.mean:+.2%} | [{r.lower:+.2%}, {r.upper:+.2%}] |"
                            for r in intervals.itertuples())
    coverage = "、".join(f"{name} {group['finance_covered'].median():.0f} 只"
                         for name, group in audits.groupby("cohort"))
    evidence = "\n".join(f"| {cohort} | {LABELS[name]} | {len(group)} | {group.rank_ic.mean():+.3f} |"
                         for (cohort, name), group in ic.loc[ic["execution"].ge("2023-01-01")].groupby(["cohort", "factor"]))
    stamp = ("以公告日及数据更新日中较晚者为可用日，最长保留报告期后 550 个日历日。"
             if args.version_aware else "以 F10 表的公告日为可用日，最长保留报告期后 200 个日历日。")
    command = "python scripts/run_fundamental_transfer.py"
    if args.version_aware:
        command += " --version-aware"
    if args.wide:
        command += " --wide"
    data_dir = output.relative_to(ROOT).as_posix()
    base_2026 = primary.loc[primary["period"].eq("2026")].set_index(["cohort", "strategy"])
    stress = results.loc[results["scenario"].eq("stress") & results["period"].eq("2026")]
    cost_table = "\n".join(f"| {r.cohort} | {LABELS[r.strategy]} | {base_2026.loc[(r.cohort, r.strategy), 'total_return']:.2%} | "
                           f"{r.total_return:.2%} | {r.max_drawdown:.2%} |" for r in stress.itertuples())
    report.write_text(f"""# A 股财务质量与跨股票池实验

原定财务候选在大盘 2021–2022 年的基准成本组内，领先者为 **{LABELS[winner]}**。候选规则固定后，在后续年份与独立披露的中盘股票池复核。现金流持续性、标准化盈利改善、现金质量与低扩张、趋势条件下的财务组合为后续探索，未参与这次筛选。[实验协议](../docs/fundamental_factor_protocol.md)

每组目标持有 {config['target_names']} 只，月度排名前 {config['retain_rank']} 名中的已有持仓优先保留。

## 结果

| 股票池 | 策略 | 2021–2022 净收益 | 2023–2025 净收益 | 2026 净收益 | 2026 最大回撤 | 2026 年化双边换手 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{outcome}

2026 截至 12 月 25 日。分段净值从前段期末重新归一并沿用持仓。表中为 20 万元初始资金及 5 个基点单边滑点。完整指标、模型训练日期与覆盖率在 `{data_dir}/` 中。

## 因子与数据质量

使用东方财富 F10 三张财务报表。{stamp}再额外等待五个交易日。每月有全套财务因子的股票中位数为 {coverage}。金融股财务分取中性，保留其量价分数。版本日期可能包含供应方维护，双日期检验用于估计结果对财务可得时间的敏感程度。[财报接口及字段说明](https://github.com/mrde89/eastmoney_F10)

岭回归仅接收已走完整个持有期的样本，至少有 12 个训练期。因子诊断用各月下一次开盘到下一调仓期开盘的同池相对收益，在至少 18 只拥有三项财务值和候选因子值的个股上计算秩相关。这里的诊断因子使用当月未平滑的排名。

| 股票池 | 因子 | 2023 年以来可对照月份 | 平均 Rank IC |
| --- | --- | ---: | ---: |
{evidence}

## 2026 配对不确定性

按同一个月，计算候选和原平滑量价的净收益差。用三个月区块重抽样得到区间，末月截至 12 月 25 日。

| 股票池 | 候选 | 平均月度净收益差 | 95% 区间 |
| --- | --- | ---: | ---: |
{uncertainty}

## 2026 滑点压力

| 股票池 | 候选 | 5 基点单边滑点净收益 | 15 基点单边滑点净收益 | 15 基点最大回撤 |
| --- | --- | ---: | ---: | ---: |
{cost_table}

运行 `{command}` 复现。历史股票池依据披露固定，结论属于这两组股票。开盘成交、冲击和可分割持仓沿用现有模拟。
""", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--version-aware", action="store_true", help="Delay records to the vendor update date if it is later")
    parser.add_argument("--wide", action="store_true", help="Use 15 stocks and a top-22 retention buffer for breadth stress")
    args = parser.parse_args()
    suffix = "_version_aware" if args.version_aware else ""
    if args.wide:
        suffix += "_wide"
    output = OUTPUT.with_name(OUTPUT.name + suffix)
    report = REPORT.with_name(REPORT.stem + suffix + REPORT.suffix)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config["minimum_weight_change"] = settings["minimum_weight_change"]
    if args.wide:
        config.update(target_names=15, retain_rank=22)
    large, _ = load_bars(config)
    conversion = conversion_parameters(config, large)
    large, large_market = extend_quotes(large, conversion[0])
    mid, mid_market = midcap_bars()
    finance = load_financials(version_aware=args.version_aware)
    rows, audits, diagnostics, intervals, daily = [], [], [], [], []
    sleeves = {}
    for cohort, (bars, index, event) in {"large": (large, large_market, conversion), "mid": (mid, mid_market, None)}.items():
        result, audit, ic, bounds, nav, sleeves[cohort] = study(cohort, bars, index, event, finance, settings, config,
                                                              max_age=550 if args.version_aware else 200)
        rows.extend(result)
        diagnostics.extend(ic)
        intervals.extend(bounds)
        audits.append(audit)
        daily.extend(frame.assign(cohort=cohort, strategy=name) for name, frame in nav.items())
    output.mkdir(parents=True, exist_ok=True)
    metrics, checks, uncertainty, signal_diagnostics = pd.DataFrame(rows), pd.concat(audits), pd.DataFrame(intervals), pd.DataFrame(diagnostics)
    for name, frame in (("metrics", metrics), ("dates", checks), ("paired", uncertainty), ("rank_ic", signal_diagnostics)):
        frame.to_csv(output / f"{name}.csv", index=False)
    pd.concat(daily).to_csv(output / "daily.csv", index_label="date")
    write_report(metrics, checks, uncertainty, signal_diagnostics, report, output, args, config)
    allocations = combined_returns(sleeves, PERIODS)
    write_allocation(allocations, output, report)
    if not (args.version_aware or args.wide):
        plot_allocation(allocations, ROOT / "reports/fundamental_allocation.png")
    print(metrics.loc[metrics["scenario"].eq("base") & metrics["period"].eq("2026"),
                      ["cohort", "strategy", "total_return", "max_drawdown"]].to_string(index=False))


if __name__ == "__main__":
    main()
