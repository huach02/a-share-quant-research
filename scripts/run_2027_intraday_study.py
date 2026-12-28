"""Validate minute-derived selection and execution on the archived monthly strategy."""
from argparse import ArgumentParser
from hashlib import sha256
import json

import pandas as pd

from download_intraday_cohort import CACHE
from download_panel import CONFIG, ROOT
from execution_replay import POLICIES, replay_batch
from intraday_research_data import load_minute_panel, tail_factor
from portfolio import simulate
from research_panel import conversion_parameters, load_bars, rebalance_dates
from run_2027_daily_variants import smooth_signals
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_research import paired_interval, performance
from run_session_factor_check import schedules_at_close
from trading_costs import TradingCosts


OUTPUT = ROOT / "reports/local/strategy_2027_intraday"
REPORT = ROOT / "reports/strategy_2027_intraday.md"
LABELS = {"core": "原月频量价", "smooth": "两期排名平滑", "tail": "平滑＋尾盘持续性",
          "tail_gate": "尾盘只检查新买入"}


def tail_schedules(base, factors):
    rolling = {}
    allowed = {}
    signal_dates = factors.index
    for execution, scores in base.items():
        signal = signal_dates[signal_dates.get_loc(execution) - 1]
        snapshot = factors.loc[signal].reindex(scores.index)
        if snapshot.count() >= .75 * len(scores):
            rank = snapshot.rank(pct=True)
            rolling[execution] = .75 * scores + .25 * rank.sub(.5).fillna(0)
            allowed[execution] = set(rank.index[rank.isna() | rank.gt(.25)])
        else:
            rolling[execution] = scores
    return rolling, allowed


def replay(execution_orders, minutes, cost, start, lot_size=0):
    batches, coverage = [], []
    for when, orders in pd.DataFrame(execution_orders).groupby("date"):
        if when < pd.Timestamp(start):
            continue
        weights = orders["quantity"].abs() * orders["previous_close"]
        covered = orders["code"].map(lambda code: minutes[code].loc[when, ["first", "previous", "open_vwap", "later_vwap", "cutoff"]].notna().all())
        value_coverage = float(weights[covered].sum() / weights.sum())
        coverage.append({"date": when, "coverage": value_coverage, "used": value_coverage >= .90})
        if value_coverage >= .90:
            for policy in POLICIES:
                filled = replay_batch(orders, minutes, when, cost, policy, lot_size=lot_size)
                batches.append(filled.loc[filled["quantity"].ne(0)])
    return pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(), pd.DataFrame(coverage)


def execution_summary(trades):
    rows = []
    subset = trades.assign(year=trades["date"].dt.year, side=trades["quantity"].gt(0).map({True: "买入", False: "卖出"}))
    subset["cost"] = subset["filled_cost"] + subset["missed_cost"]
    periods = [(str(year), group) for year, group in subset.groupby("year")]
    subset["half"] = subset["date"].dt.month.gt(6).map({False: "上半年", True: "下半年"})
    periods += [(f"{year}{half}", group) for (year, half), group in subset.groupby(["year", "half"], sort=False)]
    for period, period_trades in periods:
        for name, policy in period_trades.groupby("policy"):
            for side, selected in [("合计", policy), *policy.groupby("side")]:
                dates = selected.groupby("date")[["cost", "target_value"]].sum()
                notional = float(selected["target_value"].sum())
                rows.append({"year": period, "policy": name, "side": side, "batches": len(dates),
                             "orders": len(selected), "fill_ratio": float(selected["executed_value"].sum() / notional),
                             "cost_bps": float(selected["cost"].sum() / notional * 10_000),
                             "missed_bps": float(selected["missed_cost"].sum() / notional * 10_000),
                             "p90_batch_bps": float(dates["cost"].div(dates["target_value"]).quantile(.9) * 10_000)})
    return pd.DataFrame(rows)


def monthly_rank_ic(factor, bars, calendar):
    schedule = rebalance_dates(calendar, "M")
    schedule["exit"] = schedule["execution"].shift(-1)
    opens = pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    rows = []
    for signal, execution, end in schedule.dropna().itertuples(index=False, name=None):
        realized = opens.loc[end].div(opens.loc[execution]).sub(1)
        combined = pd.concat([factor.loc[signal].rename("factor"), realized.rename("forward")], axis=1).dropna()
        if len(combined) >= 30 and combined["factor"].nunique() > 1:
            corr = combined["factor"].rank().corr(combined["forward"].rank())
            rows.append({"execution": execution, "rank_ic": corr, "stocks": len(combined)})
    return pd.DataFrame(rows, columns=["execution", "rank_ic", "stocks"])


def paired_execution_robustness(trades):
    """Check whether one rebalance date explains the advantage over opening."""
    rows = []
    source = trades.assign(total_cost=trades["filled_cost"] + trades["missed_cost"])
    for year, group in source.groupby(source["date"].dt.year):
        pairs = group.pivot_table(index="date", columns="policy", values="total_cost", aggfunc="sum")
        target = group.loc[group["policy"].eq("open")].groupby("date")["target_value"].sum().reindex(pairs.index)
        denominator = target.sum() - target
        for policy in POLICIES:
            if policy == "open":
                continue
            gaps = pairs[policy] - pairs["open"]
            pooled = float(gaps.sum() / target.sum() * 10_000)
            trial = (gaps.sum() - gaps).div(denominator.where(denominator.gt(0))) * 10_000
            rows.append({"year": year, "policy": policy, "delta_bps": pooled,
                         "cheaper_batches": int(gaps.lt(-1e-8).sum()), "batches": len(gaps),
                         "leave_one_out_min": trial.min(), "leave_one_out_max": trial.max()})
    return pd.DataFrame(rows)


def write_report(metrics, execution, coverage, used, min_year, files, interval, ic, stress, lot_check, report_path, output, pool_size):
    factors = "\n".join(f"| {r.scenario} | {r.year} | {LABELS[r.strategy]} | {r.total_return:.2%} | "
                        f"{r.max_drawdown:.2%} | {r.annual_gross_turnover:.2f} |" for r in metrics.itertuples())
    windows = "\n".join(f"| {r.year} | {POLICIES[r.policy]} | {r.side} | {r.batches} | {r.orders} | "
                        f"{r.fill_ratio:.1%} | {r.cost_bps:+.1f} | {r.missed_bps:+.1f} | {r.p90_batch_bps:+.1f} |"
                        for r in execution.itertuples())
    ic_text = f"{ic['rank_ic'].mean():+.3f}（{len(ic)} 期）" if len(ic) else "可用截面不足"
    paired = "\n".join(f"| {r.year} | {POLICIES[r.policy]} | {r.delta_bps:+.1f} | {r.cheaper_batches}/{r.batches} | "
                       f"[{r.leave_one_out_min:+.1f}, {r.leave_one_out_max:+.1f}] |" for r in stress.itertuples())
    lots = "\n".join(f"| {r.year} | {POLICIES[r.policy]} | {r.delta_bps:+.1f} | {r.cheaper_batches}/{r.batches} |"
                     for r in lot_check.itertuples())
    report_path.write_text(f"""# 2027 候选第二、三轮：尾盘因子和订单执行

验证通过的 BaoStock 5 分钟行情文件共 {len(files)} 个，覆盖 {min_year} 年起至 2026 年末的可用日期。对照组合使用原历史大盘股股票池中的 {pool_size} 只股票。原量价组合的两期平滑版本作为新因子的对照。

## 第二轮 · 尾盘持续性

每天从 14:00 到 14:55，计算个股相对股票池中位数的尾盘收益。成交量低于过去 20 日同一窗口中位数的 75% 时，当天信号记为缺失。对最近 20 个交易日，统计相对收益为正的比例，至少需要 12 个有效日。信号覆盖至少 75% 候选股票时启用。比较两种用途：其一给尾盘因子四分之一权重，其余四分之三沿用平滑后的原量价组合；其二保留原排名，只在新增持仓时优先顺延避开尾盘分处于底部四分之一的股票，保留原有持仓判断。共有 {len(used)} 次月度调仓启用新信号。

| 成本情景 | 年份 | 组合 | 累计净收益 | 最大回撤 | 年化双边换手（倍） |
| --- | --- | --- | ---: | ---: | ---: |
{factors}

2026 年基准场景，叠加尾盘持续性相对平滑方案的平均月度净收益差为 {interval['mean']:+.2%}，三个月区块重抽样区间 [{interval['lower']:+.2%}, {interval['upper']:+.2%}]。尾盘分数与次期开盘到开盘收益的平均秩相关为 {ic_text}。分钟信号与按日记账的价格来自两个数据源。执行对照从同一来源的未复权成交额和成交量计算时段均价，未使用买卖盘报价。这是已有历史区间的增量检验。

## 第三轮 · 同一批订单比较成交方式

从平滑方案的研究账户冻结按上一收盘价计算的目标金额和可用现金，用同一供应商的未复权昨收换算计划股数。以同一供应商第一根成交线的开盘价为共同成本起点，对比 09:30–09:45 与 10:00–10:15 窗口。延后触发阈值为对订单不利的 0.5% 开盘价格跳空。每单最多模拟成交到对应窗口成交量的 5%，当窗先卖后买，延迟卖出的现金到对应窗口才可使用。未成交部分按统一的 14:30 报价计算机会成本。参与率与成交均价是日内近似，模型允许可分割的数量。四种时间规则的每期资金和目标金额相同，差异衡量执行环节。

按目标金额计算，两个窗口和截止价均有行情的比例至少为 90% 才纳入共同样本。{len(coverage)} 个信号日中有 {int(coverage['used'].sum())} 个达到该要求。缺失截止价的订单以到达价标记，详细清单保留缺失标志。正成本代表执行结果比到达参考价差。

| 区间 | 方式 | 方向 | 调仓批次 | 目标订单数 | 完成比例 | 总成本（基点） | 未成交机会成本（基点） | 批次成本90分位（基点） |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{windows}

### 按调仓日做成对复核

相对开盘方案的成本差按目标成交金额汇总，负数表示更便宜。逐次去掉一个调仓批次重算成本差，用来检查结果是否受单日主导。

| 年份 | 方式 | 成本差（基点） | 更便宜的批次 | 每次剔除一批后的差值范围（基点） |
| --- | --- | ---: | ---: | ---: |
{paired}

### 整手敏感性

同样的订单金额，用昨收换算股数后统一向下取 100 股的整数倍。先在两种规则中统一舍去不足 100 股的目标数量，再按各窗口的成交量和现金取整、重算费用。这是整数手的敏感性检验，暂未模拟底仓零股清仓和整手执行后的跨月持仓变化。

| 年份 | 方式 | 相对开盘成本差（基点） | 更便宜的批次 |
| --- | --- | ---: | ---: |
{lots}

信号日冻结的订单与成对执行结果记录在 `{output.relative_to(ROOT).as_posix()}/`。成交费用与滑点同[成本研究](frequency_factor_screen.md)，执行损失口径参考 [CFA Institute](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/trade-strategy-execution)。
""", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--minute-years", choices=["2026_2026", "2025_2026", "2024_2026"], default="2026_2026")
    parser.add_argument("--covered-universe", action="store_true", help="Run a restricted-pool check on the available cache")
    args = parser.parse_args()
    min_year = int(args.minute_years.split("_")[0])
    suffix = "_cache" if args.covered_universe else ""
    snapshot = json.loads((CACHE / f"snapshot_{args.minute_years}{suffix}.json").read_text(encoding="utf-8"))
    hashes = snapshot["sha256"].copy()
    bridge = CACHE / "snapshot_bridge_2026.json"
    if bridge.exists() and min_year == 2026 and not args.covered_universe:
        hashes.update(json.loads(bridge.read_text(encoding="utf-8")))
    files = [CACHE / name for name in hashes]
    if any(sha256(path.read_bytes()).hexdigest() != hashes[path.name] for path in files):
        raise ValueError("Minute cache does not match its manifest")

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    bars, _ = load_bars(config)
    conversion = conversion_parameters(config, bars)
    bars, index = extend_quotes(bars, conversion[0])
    if args.covered_universe:
        covered = {name.split("_")[1].split(".")[0] for name in snapshot["sha256"] if name.startswith("2026_")}
        if len(covered) < 32:
            raise ValueError("Need at least 32 covered names for the restricted-pool check")
        bars = {code: frame for code, frame in bars.items() if code in covered or code in conversion[:2]}
    panel = load_minute_panel(bars, files)
    core = schedules_at_close(bars, index, config)["core"]
    smooth = smooth_signals(core)
    observed = tail_factor(panel)
    tail, dates = tail_schedules(smooth, observed)
    ic = monthly_rank_ic(observed, bars, index.index)

    metrics, intents = [], []
    variants = {"core": core, "smooth": smooth, "tail": tail, "tail_gate": smooth}
    for scenario in ("base", "stress"):
        inputs = settings["scenarios"][scenario]
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], inputs["slippage_bps"])
        daily_by_name = {}
        for name, schedule in variants.items():
            daily, _ = simulate(bars, schedule, config, conversion, 0, initial_cash=inputs["initial_cash"],
                                trading_costs=costs, entry_filter=dates if name == "tail_gate" else None,
                                intents=intents if scenario == "base" and name == "smooth" else None)
            daily_by_name[name] = daily
            for year in range(min_year, 2027):
                metrics.append({"scenario": scenario, "strategy": name, "year": year,
                                **performance(daily, f"{year}-01-01", f"{year+1}-01-01")})
        if scenario == "base":
            orders, coverage = replay(intents, panel, costs, f"{min_year}-01-01")
            rounded, _ = replay(intents, panel, costs, f"{min_year}-01-01", lot_size=100)
            interval = paired_interval(daily_by_name["tail"], daily_by_name["smooth"], "2026-01-01")
    results = pd.DataFrame(metrics)
    execution = execution_summary(orders) if not orders.empty else pd.DataFrame()
    stress = paired_execution_robustness(orders) if not orders.empty else pd.DataFrame()
    lot_check = paired_execution_robustness(rounded) if not rounded.empty else pd.DataFrame()
    output = OUTPUT.with_name(OUTPUT.name + suffix)
    report = output / "preliminary.md" if args.covered_universe else REPORT
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "factor_metrics.csv", index=False)
    pd.DataFrame(intents).to_csv(output / "frozen_intents.csv", index=False)
    orders.to_csv(output / "matched_orders.csv", index=False)
    coverage.to_csv(output / "window_coverage.csv", index=False)
    execution.to_csv(output / "execution_metrics.csv", index=False)
    stress.to_csv(output / "execution_paired.csv", index=False)
    lot_check.to_csv(output / "execution_round_lots.csv", index=False)
    ic.to_csv(output / "tail_rank_ic.csv", index=False)
    write_report(results, execution, coverage, dates, min_year, files, interval, ic, stress, lot_check, report, output, len(bars))
    print(results[["scenario", "strategy", "year", "total_return"]].to_string(index=False), flush=True)
    print(execution.loc[execution["side"].eq("合计")].to_string(index=False) if not execution.empty else "No comparable order batches")


if __name__ == "__main__":
    main()
