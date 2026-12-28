"""Validate a frozen small-order rule across both order directions and calendars."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from active_overlay import optimize_target, rank_tilt, risk_snapshots
from download_fundamental_inputs import HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION
from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, load_bars
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_fundamental_transfer import midcap_bars
from run_institutional_strategy import etf_references, make_schedules
from run_lot_execution import MODELS, price_coverage, raw_lots
from run_portfolio_refinement import risk_inputs
from run_research import performance
from trading_costs import TradingCosts


OUTPUT = ROOT / "reports/local/execution_validation"
REPORT = ROOT / "reports/execution_validation.md"
CHART = REPORT.with_suffix(".png")
SAMPLES = {"large_2025": "大盘 2025", "large_2026": "大盘 2026", "mid_2026": "中盘 2026",
           "large_2024": "大盘 2024", "third_2025": "第三组 2025", "large_2023": "大盘 2023", "mid_2025": "中盘 2025"}
NEW = {"large_2024", "third_2025"}
CONFIRM = {"large_2023", "mid_2025"}
POLICIES = {"base": "原整手规则", "fee": "双向费用门槛", "buy": "只过滤买入", "sell": "只过滤卖出",
            "drift": "费用门槛加仓位偏离上限", "frozen": "冻结目标加费用门槛", "delay_base": "整体延后3个交易日",
            "delay_fee": "延后3日加费用门槛", "odd": "隔月调仓（奇数月）", "even": "隔月调仓（偶数月）",
            "sell_drift": "卖单过滤加偏离上限", "sell_priority": "卖单过滤加新仓优先", "sell_restore": "新仓资金不足时恢复卖单"}
REFERENCES = {"fee": "base", "buy": "base", "sell": "base", "drift": "base", "frozen": "base",
              "delay_base": "base", "delay_fee": "delay_base", "odd": "base", "even": "base",
              "sell_drift": "sell", "sell_priority": "sell", "sell_restore": "sell_priority"}


def validation_window(samples):
    return np.select([samples.isin(NEW), samples.isin(CONFIRM)], ["新增验证", "卖单复验"], default="此前样本")


def open_prices(bars):
    return pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()})


def delay_weights(weights, trading, length):
    shifted = {trading[trading.get_loc(day) + length]: target for day, target in weights.items()}
    if len(shifted) != len(weights):
        raise ValueError("Delayed batches collided")
    return shifted


def prepare(bars, market, event, config):
    fixed, adaptive, calendar, _ = make_schedules(bars, market, event, config)
    sizing, *_ = risk_inputs(bars, market, calendar)
    signals = calendar.set_index("execution")["signal"].reindex(fixed.keys())
    return fixed, adaptive, sizing, risk_snapshots(bars, market, signals)


def order_events(records, prices, event, end):
    labelled = []
    pool_returns = {}
    for row in records:
        day, code = row["date"], row["code"]
        reference = prices.at[day, code]
        offset = prices.index.get_loc(day)
        for distance in (1, 5, 20):
            exit_pos = offset + distance
            if exit_pos >= len(prices.index) or prices.index[exit_pos] > end:
                continue
            exit_day = prices.index[exit_pos]
            finish = prices.at[exit_day, code]
            if event is not None and code == event[0] and day < event[2] <= exit_day:
                finish = prices.at[exit_day, event[1]] * event[3]
            if not np.isfinite(reference) or not np.isfinite(finish) or reference <= 0 or finish <= 0:
                continue
            pair = (day, exit_day)
            if pair not in pool_returns:
                pool_returns[pair] = (prices.loc[exit_day] / prices.loc[day] - 1).median()
            direction = 1 if row["side"] == "buy" else -1
            movement = direction * row["notional"] * (finish / reference - 1)
            relative = movement - direction * row["notional"] * pool_returns[pair]
            labelled.append({**row, "horizon": distance, "exit": exit_day, "movement": movement,
                             "net_trade_value": movement - row["fees"], "net_relative_value": relative - row["fees"]})
    return labelled


def evaluate(sample, bars, market, event, config, settings, prepared):
    fixed, adaptive, sizing, risk = prepared
    year = int(sample[-4:])
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    dates = [day for day in fixed if day.year == year]
    annual_bars = {code: frame.loc[:end] for code, frame in bars.items()}
    lots = raw_lots(sample, bars)
    prices = open_prices(annual_bars)
    trading = market.loc[:end].index
    price_coverage(lots, bars, dates)
    expanded = [trading[trading.get_loc(day) + 3] for day in dates]
    price_coverage(lots, bars, expanded)
    metrics, days, trades_audit, events = [], [], [], []
    capital = 100_000

    def optimization(day, scores, previous):
        return optimize_target(scores, previous, risk[day], .016)[0]

    for slip in (5, 15):
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], slip)
        for model in MODELS:
            schedule = {day: (adaptive if model == "adaptive" else fixed)[day] for day in dates}
            chosen = optimization if model == "adaptive" else rank_tilt if model == "tilt" else None
            targets, audit = {}, []
            standard = {"target_rule": chosen, "sizing": sizing if model == "downside" else None}
            parameters = {"initial_cash": capital, "trading_costs": costs, "lot_values": lots,
                          "lot_weight_cap": .06 if model == "adaptive" else None}

            def run(policy, calendar, rules):
                entries = [] if sample in CONFIRM else None
                daily, fills = simulate(annual_bars, calendar, config, event, 0, **parameters, **rules, entry_audit=entries)
                # Delayed portfolios wait in cash until their first scheduled trade.
                returns = daily["return"].reindex(trading[trading >= dates[0]], fill_value=0)
                padded = daily.reindex(returns.index)
                padded["return"] = returns
                padded["nav"] = daily["nav"].reindex(returns.index, fill_value=capital)
                padded["cash_weight"] = daily["cash_weight"].reindex(returns.index, fill_value=1)
                for key in ("gross_turnover", "fees", "blocked_orders", "holdings"):
                    padded[key] = daily[key].reindex(returns.index, fill_value=0)
                planned = sum(row["entry_planned"] for row in entries) if entries is not None else 0
                completed = sum(row["entry_filled"] for row in entries) if entries is not None else 0
                metrics.append({"sample": sample, "slippage": slip, "model": model, "policy": policy,
                                "batches": len(calendar), "fees": float(padded["fees"].sum()), "trades": len(fills),
                                "entry_completion": completed / planned if planned > 0 else np.nan,
                                **performance(padded, start)})
                days.append(padded.assign(sample=sample, slippage=slip, model=model, policy=policy))
                return padded

            base = run("base", schedule, {**standard, "target_log": targets})
            fee = {"maintenance_fee_bps": 35}
            run("fee", schedule, {**standard, **fee, "maintenance_audit": audit if slip == 5 else None})
            sell_rules = {**standard, **fee, "maintenance_sides": ("sell",)}
            run("sell", schedule, sell_rules)
            if audit:
                tagged = [{**row, "sample": sample, "model": model} for row in audit]
                trades_audit.extend(tagged)
                events.extend(order_events(tagged, prices, event, end))
            if sample in CONFIRM:
                run("sell_drift", schedule, {**sell_rules, "maintenance_drift": .015})
                run("sell_priority", schedule, {**sell_rules, "entry_budget": "priority"})
                run("sell_restore", schedule, {**sell_rules, "entry_budget": "restore"})
                continue
            run("buy", schedule, {**standard, **fee, "maintenance_sides": ("buy",)})
            run("drift", schedule, {**standard, **fee, "maintenance_drift": .015})

            def unchanged_target(day, scores, previous):
                return scores

            frozen_base, _ = simulate(annual_bars, targets, config, event, 0, **parameters, target_rule=unchanged_target)
            if not np.allclose(frozen_base["nav"], base["nav"], rtol=1e-10, atol=1e-9):
                raise ValueError(f"Archived original targets do not replay exactly for {sample}, {model}")
            frozen = {"target_rule": unchanged_target}
            run("frozen", targets, {**frozen, **fee})
            delayed = delay_weights(targets, trading, 3)
            run("delay_base", delayed, frozen)
            run("delay_fee", delayed, {**frozen, **fee})
            for label, remainder in (("odd", 1), ("even", 0)):
                selected = {day: scores for day, scores in targets.items() if day == dates[0] or day.month % 2 == remainder}
                run(label, selected, frozen)
    return metrics, days, trades_audit, events


def monthly_effects(daily):
    compounded = daily.assign(month=daily.index.to_period("M")).groupby(
        ["sample", "slippage", "model", "policy", "month"], sort=False)["return"].agg(lambda x: (1 + x).prod() - 1)
    spread = compounded.unstack("policy")
    return pd.DataFrame({rule: spread[rule] - spread[reference] for rule, reference in REFERENCES.items() if rule in spread})


def block_interval(values):
    changes = values.to_numpy()
    count = len(changes)
    rng = np.random.default_rng(42)
    starts = np.flatnonzero(values.index.asi8[2:] - values.index.asi8[:-2] == 2)
    if not len(starts):
        raise ValueError("An interval needs at least three contiguous calendar months")
    selected = rng.choice(starts, size=(5000, (count + 2) // 3, 1))
    indices = (selected + np.arange(3)).reshape(5000, -1)[:, :count]
    lower, upper = np.quantile(changes[indices].mean(axis=1), [.025, .975])
    return {"months": count, "mean": changes.mean(), "lower": lower, "upper": upper}


def compare(metrics, daily):
    dimensions = ["sample", "slippage", "model"]
    history = metrics.set_index([*dimensions, "policy"])
    columns = ["total_return", "max_drawdown", "mean_cash", "fees", "trades"]
    available = history.index.get_level_values("policy")
    deltas = [(history.xs(name, level="policy")[columns] - history.xs(reference, level="policy")[columns]).dropna().assign(policy=name)
              for name, reference in REFERENCES.items() if name in available]
    diff = pd.concat(deltas).reset_index()
    diff["window"] = validation_window(diff["sample"])
    monthly = monthly_effects(daily).reset_index()
    monthly["window"] = validation_window(monthly["sample"])
    groups = []
    for (window, slippage), rows in monthly.groupby(["window", "slippage"]):
        # Collapse models and cohorts that share the same calendar month before sampling.
        calendar = rows.groupby("month")[[key for key in REFERENCES if key in rows]].mean().sort_index()
        groups.extend({"window": window, "slippage": slippage, "policy": policy, **block_interval(calendar[policy].dropna())}
                      for policy in calendar if calendar[policy].notna().any())
    return diff, pd.DataFrame(groups), monthly


def attribute_sell_only(daily, etfs):
    rows = []
    controlled = daily.loc[daily["policy"].isin(["base", "sell"])]
    for (sample, slippage, model), group in controlled.groupby(["sample", "slippage", "model"]):
        baseline = group.loc[group["policy"].eq("base")].sort_index()
        candidate = group.loc[group["policy"].eq("sell")].sort_index()
        if not baseline.index.equals(candidate.index):
            raise ValueError("Attribution paths do not share the same dates")
        benchmark = etfs[sample.split("_")[0]].reindex(baseline.index)
        if benchmark.isna().any():
            raise ValueError("Attribution is missing ETF returns")
        ref_fee = baseline["fees"] / baseline["nav"].shift(1, fill_value=100_000)
        sale_fee = candidate["fees"] / candidate["nav"].shift(1, fill_value=100_000)
        cash_gap = baseline["cash_weight"].shift(1, fill_value=1) - candidate["cash_weight"].shift(1, fill_value=1)
        direct_fee = float((ref_fee - sale_fee).sum())
        market = float((cash_gap * benchmark).sum())
        net = float((candidate["return"] - baseline["return"]).sum())
        rows.append({"sample": sample, "slippage": slippage, "model": model, "net_daily_sum": net,
                     "direct_fee": direct_fee, "market_exposure": market, "holdings_residual": net - direct_fee - market})
    data = pd.DataFrame(rows)
    return data.assign(window=validation_window(data["sample"]))


def plot_comparison(intervals):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    rules = ["fee", "buy", "sell", "drift", "frozen", "delay_fee"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    coordinates = np.arange(len(rules))
    for window, delta, color in (("此前样本", -.18, "#7C8C9E"), ("新增验证", 0, "#107B70"), ("卖单复验", .18, "#B36542")):
        data = intervals.loc[intervals["slippage"].eq(5) & intervals["window"].eq(window)].set_index("policy").reindex(rules)
        if data["mean"].isna().all():
            continue
        center = 100 * data["mean"].to_numpy()
        left = 100 * (data["mean"] - data["lower"]).to_numpy()
        right = 100 * (data["upper"] - data["mean"]).to_numpy()
        ax.errorbar(center, coordinates + delta, xerr=[left, right], fmt="o", capsize=3, color=color, label=window)
    ax.axvline(0, color="#A1AAB6", lw=.9)
    ax.set(yticks=coordinates, yticklabels=[POLICIES[key] for key in rules], xlabel="平均月度扣费收益差（百分点）")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.23)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("小单过滤在此前样本与新增交易回放中的表现", loc="left")
    fig.savefig(CHART, dpi=165, facecolor="white")
    plt.close(fig)


def write_report(diff, intervals, events, metrics, attribution):
    table = diff.groupby(["window", "slippage", "policy"]).agg(
        net=("total_return", "median"), wins=("total_return", lambda s: int(s.gt(1e-10).sum())),
        count=("total_return", "size"), fees=("fees", "median"), trades=("trades", "median"),
        cash=("mean_cash", "median"), drawdown=("max_drawdown", "median")).reset_index()
    table = table.merge(intervals, on=["window", "slippage", "policy"], validate="one_to_one")
    head = "\n".join(f"| {r.window} | {r.slippage} | {POLICIES[r.policy]} | {r.net:+.2%} | {r.wins}/{r.count} | "
                     f"{r.fees:+.0f} | {r.trades:+.0f} | {r.cash:+.2%} | {r.drawdown:+.2%} | "
                     f"{r.mean:+.2%} [{r.lower:+.2%}, {r.upper:+.2%}] |" for r in table.itertuples())
    main = diff.loc[diff["policy"].isin(["fee", "buy", "sell", "drift"]) & diff["slippage"].eq(5)]
    folds = "\n".join(f"| {SAMPLES[r.sample]} | {MODELS[r.model]} | {POLICIES[r.policy]} | {r.total_return:+.2%} | {r.fees:+.0f} |"
                      for r in main.itertuples())
    orders = events.assign(window=validation_window(events["sample"]))
    by_event = orders.groupby(["window", "side", "skipped", "horizon"]).agg(
        count=("notional", "size"), amount=("notional", "sum"), fees=("fees", "sum"),
        movement=("movement", "sum"), net=("net_trade_value", "sum"), relative=("net_relative_value", "sum")).reset_index()
    micro = "\n".join(f"| {r.window} | {'买入' if r.side == 'buy' else '卖出'} | {'被门槛过滤' if r.skipped else '保留'} | {r.horizon} | "
                      f"{r.count} | {r.movement/r.amount:+.2%} | {r.fees/r.amount:.2%} | {r.net/r.amount:+.2%} | {r.relative/r.amount:+.2%} |"
                      for r in by_event.itertuples())
    funded = metrics.loc[metrics["sample"].isin(CONFIRM)].groupby(["slippage", "policy"])["entry_completion"].median()
    funding_rows = "\n".join(f"| {slip} | {POLICIES[policy]} | {rate:.2%} |" for (slip, policy), rate in funded.items())
    components = attribution.groupby(["window", "slippage"])[["net_daily_sum", "direct_fee", "market_exposure", "holdings_residual"]].mean()
    attribution_rows = "\n".join(f"| {window} | {slip} | {r['net_daily_sum']:+.2%} | {r['direct_fee']:+.2%} | "
                                 f"{r['market_exposure']:+.2%} | {r['holdings_residual']:+.2%} |"
                                 for (window, slip), r in components.iterrows())
    key = table.set_index(["window", "slippage", "policy"])
    REPORT.write_text(f"""# A 股存量订单费用门槛的验证

冻结上一轮的 35 基点费用门槛和已有信号，在大盘 2025、大盘 2026、原中盘 2026 三段上复算。新增大盘 2024 和第三组 2025 的不复权日线交易回放。新增段此前用于因子研究，尚未用于这条整手费用规则的回放。每段从 10 万元现金启动，2026 年截至 12 月 25 日。三组模型是下行波动配权、分散排名和动态增强。[上一轮](lot_execution.md)

5 基点滑点下，双向过滤的年净收益差中位数从此前样本的 **{key.loc[('此前样本', 5, 'fee'), 'net']:+.2%}** 变为新增验证的 **{key.loc[('新增验证', 5, 'fee'), 'net']:+.2%}**。只过滤存量小卖单在新增验证的中位数为 **{key.loc[('新增验证', 5, 'sell'), 'net']:+.2%}**，到卖单复验为 **{key.loc[('卖单复验', 5, 'sell'), 'net']:+.2%}**。两种费用规则的省费变化比净收益变化更稳定。卖单复验中新仓优先改善成交完成率，净收益增量仍有较大波动。

![实证月度对照](execution_validation.png)

## 逐层变化

1. **分买卖方向。** 35 基点只用于既有持仓且仍在目标组合内的订单，分别保留双向、只买入、只卖出三种。估计费用包含最低佣金、过户费、滑点以及卖出适用的印花税。新开仓、清仓沿用原成交规则。
2. **约束偏离。** 在双向门槛上，目标持仓与开盘持仓相差超过账户资产 1.5 个百分点时，执行原始调仓规则。该值用于检验风险覆盖，参数和费用阈值在这轮新增样本结果之前固定。
3. **冻结组合目标。** 先用原规则走完一条组合路径，记下每期信号生成的目标权重，再用完全相同的目标做费用门槛对照。这样可以减少动态增强优化器及前排名保留规则对下一期选择的反馈。原规则采用冻结目标复跑时逐日净值必须一致。
4. **交叉检查执行时点与频次。** 将上述同一目标延后 3 个交易日，分别检验有、无费用门槛。另从同一个起始日进入，再按奇数月或偶数月执行冻结目标。延后的费用规则相对同样延后的原规则，其余各行相对原月初调仓。隔月版本按原整手逻辑执行。
5. **再换两段检验卖单。** 上述两轮结果出来后才将只过滤小卖单定为复验规则，使用大盘 2023 和原中盘 2025。检验在费用门槛之外是否需要再保护较大的仓位偏离，或优先把资金分给新仓。新仓资金仍不足时，只按费率从低到高恢复原先跳过的卖单，到预算够为止。仓位上限和新仓优先均相对只有卖单门槛，恢复卖单相对新仓优先。

交易约束沿用不复权价格确定百股金额、复权记账的研究模型。大盘 2026 取分钟第一段开盘，其余为日线不复权开盘。对存量仓位设置不交易区域的动机可见有交易成本的组合研究。[买入与持有的门槛差](https://academic.oup.com/rfs/article-abstract/29/1/104/1844518) · [交易成本下的再平衡](https://www.tandfonline.com/doi/abs/10.1080/17442508.2011.651219)

## 分样本结果

年度指标取模型与样本组合的中位数。月度收益差先在同一个真实日历月内合并多个模型和股票池，再按三个连续日历月组成区块重抽样，避免把同期收益当作独立观测。12 月 2026 年为部分月份。区间未做多重比较校正。

| 样本 | 单边滑点（bp） | 改动 | 年净收益差 | 收益改善 | 模拟费用差（元） | 成交笔数差 | 平均现金差 | 最大回撤变化 | 平均月度差及 95% 区间 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{head}

| 样本 | 模型 | 费用门槛 | 年净收益差（5bp） | 模拟费用差（元） |
| --- | --- | --- | ---: | ---: |
{folds}

卖单复验中的新仓完成率以成交金额除以按原始价格向下取整后的新仓计划金额。各策略的持仓路径会产生不同计划。

| 单边滑点（bp） | 规则 | 新仓金额完成率中位数 |
| ---: | --- | ---: |
{funding_rows}

## 省费、总仓位与持股路径

对只过滤小卖单和原规则，用每日模拟费用除以上一日净值计算直接费用差。上一日股票仓位之差乘对应 ETF 披露日净值收益，估算总仓位贡献。其余为持股与撮合路径残差，包含个股、调仓日盘中仓位和交互项。表中先对日收益差求和，再在同组取均值。该拆解与复利累计收益采用不同口径。

| 样本 | 单边滑点（bp） | 日净收益差加总 | 直接费用贡献 | 总仓位贡献近似 | 持股及其他残差 |
| --- | ---: | ---: | ---: | ---: | ---: |
{attribution_rows}

## 实际被过滤的订单

对 5 基点双向费用门槛运行中的可成交存量订单，记录费用检查前的整手名义金额和是否被过滤。以当日开盘到随后第 1、5、20 个交易日的开盘计算买入或卖出的局部价格效应，再扣该笔模拟费用。另扣同窗口股票池收益中位数估算相对值。正值表示在这个时间窗口执行该笔买入或卖出事后有利。事件间可能重叠，按名义额加权，跳单后的资金和持仓反馈另由组合回放检验。

| 样本 | 买卖 | 订单状态 | 持有窗口（日） | 样本订单数 | 价格效应 | 模拟费用率 | 当时执行的事后收益 | 当时执行的相对收益 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{micro}

复现命令 `python scripts/run_execution_validation.py`。逐日净值、交易日志、事件和按真实日历合并的收益差写入 `reports/local/execution_validation/`。
""", encoding="utf-8")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    large, _ = load_bars(config)
    event = conversion_parameters(config, large)
    large, large_index = extend_quotes(large, event[0])
    mid, mid_index = midcap_bars()
    third, third_index = midcap_bars(HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION)
    third_event = conversion_parameters({"conversion": HOLDOUT_CONVERSION}, third, cache=HOLDOUT_CACHE)
    groups = {"large": (large, large_index, event), "mid": (mid, mid_index, None), "third": (third, third_index, third_event)}
    metrics, daily, orders, events = [], [], [], []
    with threadpool_limits(1):
        prepared = {group: prepare(*inputs, config) for group, inputs in groups.items()}
        for sample in SAMPLES:
            group = sample.split("_")[0]
            ms, ds, os, es = evaluate(sample, *groups[group], config, settings, prepared[group])
            metrics.extend(ms)
            daily.extend(ds)
            orders.extend(os)
            events.extend(es)
            print(f"Completed {sample}", flush=True)
    metrics, daily, orders, events = pd.DataFrame(metrics), pd.concat(daily), pd.DataFrame(orders), pd.DataFrame(events)
    changes, intervals, monthly = compare(metrics, daily)
    attribution = attribute_sell_only(daily, etf_references(large_index.loc["2021-01-01":].index))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = {"metrics": metrics, "changes": changes, "paired_monthly": intervals, "monthly": monthly,
               "maintenance_orders": orders, "order_events": events, "sell_attribution": attribution,
               "daily": daily.rename_axis("date").reset_index()}
    for name, data in records.items():
        data.to_csv(OUTPUT / f"{name}.csv", index=False)
    plot_comparison(intervals)
    write_report(changes, intervals, events, metrics, attribution)
    print(changes.groupby(["window", "slippage", "policy"])["total_return"].median().round(4).to_string())


if __name__ == "__main__":
    main()
