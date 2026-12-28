"""Compare discrete buy sizing on the same monthly A-share target rules."""
from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

from active_overlay import optimize_target, rank_tilt, risk_snapshots
from download_lot_quotes import CACHE
from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, load_bars
from run_factor_forward_check import extend_quotes, read_quotes
from run_factor_screen import SETTINGS
from run_fundamental_transfer import midcap_bars
from run_institutional_strategy import etf_references, make_schedules, minute_sample
from run_portfolio_refinement import risk_inputs
from run_research import paired_interval, performance
from trading_costs import TradingCosts


OUTPUT = ROOT / "reports/local/lot_execution"
REPORT = ROOT / "reports/lot_execution.md"
CHART = REPORT.with_suffix(".png")
SAMPLES = {"large_2025": "大盘 2025", "large_2026": "大盘 2026", "mid_2026": "中盘 2026"}
MODELS = {"downside": "下行波动配权", "tilt": "分散排名", "adaptive": "动态增强"}
POLICIES = {"down": "按比例缩单后取整", "recycle": "目标内补单", "bounded": "小幅越过目标补单",
            "fee_band": "存量小单费用门槛（35bp）", "fee_25": "存量小单费用门槛（25bp）", "fee_45": "存量小单费用门槛（45bp）"}
FEE_LIMITS = {"fee_band": 35, "fee_25": 25, "fee_45": 45}
SCENARIOS = {"small": (50_000, 5), "base": (100_000, 5), "stress": (100_000, 15), "scale": (1_000_000, 5)}


def raw_lots(sample, bars):
    if sample == "large_2026":
        return pd.DataFrame({code: quotes["first"] * 100 for code, quotes in minute_sample(bars).items()})
    directory = CACHE / sample
    hashes = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
    prices = {}
    for code, bar in bars.items():
        if code.startswith("688") or not code.startswith(("0", "3", "6")):
            raise ValueError(f"Unsupported board-lot rule for {code}")
        symbol = ("sh" if code.startswith("6") else "sz") + code
        path = directory / f"{symbol}_raw.csv"
        if path.name not in hashes and bar.loc[sample[-4:], "close"].notna().sum() == 0:
            prices[code] = pd.Series(index=bar.index, dtype=float)
            continue
        if sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"Raw quote changed: {path.name}")
        source = read_quotes(path)
        if len(source.index.difference(bar.index)) or not source.index.is_unique:
            raise ValueError(f"Raw quote dates do not match the trading calendar: {code}")
        prices[code] = source["open"].reindex(bar.index) * 100
    return pd.DataFrame(prices)


def price_coverage(lots, bars, dates):
    opening = pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()}).loc[dates]
    known = lots.loc[dates].gt(0) & opening.notna()
    coverage = known.sum(axis=1) / opening.notna().sum(axis=1)
    if coverage.min() < .90:
        raise ValueError(f"Fewer than 90% of live names have raw prices on {coverage.idxmin().date()}")
    return coverage


def study(sample, bars, market, event, prepared, config, settings):
    fixed, adaptive, sizing, risk = prepared
    year = int(sample[-4:])
    start, end = f"{year}-01-01", f"{year}-12-31"
    lots = raw_lots(sample, bars)
    annual_bars = {code: frame.loc[:end] for code, frame in bars.items()}
    dates = [day for day in fixed if day.year == year]
    coverage = price_coverage(lots, bars, dates)
    metrics, audits, intervals, daily = [], [], [], []

    def target(day, scores, previous):
        return optimize_target(scores, previous, risk[day], .016)[0]

    benchmark_returns = etf_references(market.loc["2021-01-01":].index)
    benchmark = benchmark_returns["large" if sample.startswith("large") else "mid"]
    for case, (capital, slippage) in SCENARIOS.items():
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], slippage)
        for model in MODELS:
            trace, curves = [], {}
            schedule = {day: (adaptive if model == "adaptive" else fixed)[day] for day in dates}
            rule = target if model == "adaptive" else rank_tilt if model == "tilt" else None
            for policy in POLICIES:
                if policy in ("fee_25", "fee_45") and case not in ("base", "stress"):
                    continue
                curve, trades = simulate(annual_bars, schedule, config, event, 0, initial_cash=capital, trading_costs=costs,
                                         target_rule=rule, sizing=sizing if model == "downside" else None, lot_values=lots,
                                         lot_policy="down" if policy in FEE_LIMITS else policy,
                                         lot_audit=trace if policy == "down" else None,
                                         lot_weight_cap=.06 if model == "adaptive" else None,
                                         maintenance_fee_bps=FEE_LIMITS.get(policy))
                curves[policy] = curve
                stats = performance(curve, start)
                residual = curve["return"] - benchmark.reindex(curve.index)
                metrics.append({"sample": sample, "scenario": case, "model": model, "policy": policy,
                                "deals": len(trades), "cash_fees": float(curve["fees"].sum()),
                                "tracking_error": float(residual.std() * 252 ** .5), **stats})
                daily.append(curve.assign(sample=sample, scenario=case, model=model, policy=policy))
                if policy == "down":
                    continue
                baseline = curves["down"]
                exposure = baseline["cash_weight"].shift(1, fill_value=1) - curve["cash_weight"].shift(1, fill_value=1)
                gross_effect = float((exposure * benchmark).sum())
                bounds = paired_interval(curve, baseline, start)
                intervals.append({"sample": sample, "scenario": case, "model": model, "policy": policy,
                                  "cash_exposure_proxy": gross_effect, **bounds})
            audits.extend({**row, "sample": sample, "scenario": case, "model": model,
                           "raw_coverage": coverage.at[row["date"]]} for row in trace)
    return metrics, audits, intervals, daily


def rollup(metrics, audit):
    shared = audit.pivot(index=["sample", "scenario", "model", "date"], columns="order_policy",
                         values=["cash_left", "target_error", "filled_buy", "buy_count"])
    if shared.isna().any().any():
        raise ValueError("Same-state policies do not share all decision dates")
    detail, paired = [], []
    for (sample, scenario, model), rows in shared.groupby(level=["sample", "scenario", "model"]):
        m = metrics.query("sample == @sample and scenario == @scenario and model == @model").set_index("policy")
        for rule in ("recycle", "bounded"):
            before, after = m.loc["down"], m.loc[rule]
            cash = rows["cash_left"]["down"] - rows["cash_left"][rule]
            error = rows["target_error"]["down"] - rows["target_error"][rule]
            detail.append({"sample": sample, "scenario": scenario, "model": model, "policy": rule,
                           "on_day_cash_reduction": cash.mean(), "target_error_reduction": error.mean(),
                           "same_state_initial_cash": rows["cash_left"]["down"].mean(),
                           "same_state_final_cash": rows["cash_left"][rule].mean(),
                           "cash_improved_months": int(cash.gt(1e-8).sum()),
                           "return_before": before.total_return, "return_after": after.total_return,
                           "mean_cash_before": before.mean_cash, "mean_cash_after": after.mean_cash,
                           "drawdown_before": before.max_drawdown, "drawdown_after": after.max_drawdown,
                           "relative_error_change": after.tracking_error - before.tracking_error,
                           "fee_delta": after.cash_fees - before.cash_fees})
        base = audit.loc[audit["sample"].eq(sample) & audit["scenario"].eq(scenario) & audit["model"].eq(model) &
                         audit["order_policy"].eq("down")]
        paired.append({"sample": sample, "scenario": scenario, "model": model,
                       "sub_lot_fraction": base["sub_lot_buy"].sum() / base["planned_buy"].sum(),
                       "raw_coverage_min": base["raw_coverage"].min()})
    return pd.DataFrame(detail), pd.DataFrame(paired)


def plot_outcomes(overview):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    base = overview.loc[overview["scenario"].eq("base")].assign(
        net=lambda f: 100 * (f.return_after - f.return_before),
        released=lambda f: 100 * f.on_day_cash_reduction)
    fig, ax = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
    colors = {"recycle": "#207A70", "bounded": "#A7623D"}
    shapes = {"downside": "o", "adaptive": "s", "tilt": "^"}
    for (policy, model), rows in base.groupby(["policy", "model"]):
        ax.scatter(rows["released"], rows["net"], marker=shapes[model], color=colors[policy], s=47, alpha=.87)
    ax.axhline(0, lw=1, color="#8290A0")
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.set(xlabel="相同订单状态下的调仓日现金减少（百分点）", ylabel="闭环年度净收益变化（百分点）")
    ax.set_title("10 万元整手账户的资金释放与净收益", loc="left", pad=10)
    methods = [Line2D([], [], color=color, ls="", marker="o", label=POLICIES[name]) for name, color in colors.items()]
    models = [Line2D([], [], color="#626F7D", ls="", marker=marker, label=MODELS[name]) for name, marker in shapes.items()]
    ax.legend(handles=methods + models, frameon=False, loc="lower right", ncols=2, fontsize=9)
    fig.savefig(CHART, dpi=165, facecolor="white")
    plt.close(fig)


def fee_decomposition(daily):
    cash_paths = []
    used = daily.loc[daily["policy"].isin(["down", *FEE_LIMITS])]
    for (sample, scenario, model, policy), rows in used.groupby(["sample", "scenario", "model", "policy"]):
        path = rows.sort_index()
        capital = SCENARIOS[scenario][0]
        fee_rate = path["fees"] / path["nav"].shift(1, fill_value=capital)
        gross_value = (1 + path["return"] + fee_rate).prod()
        cash_paths.append({"sample": sample, "scenario": scenario, "model": model, "policy": policy,
                           "gross_path": gross_value, "net_path": float((1 + path["return"]).prod())})
    paths = pd.DataFrame(cash_paths).set_index(["sample", "scenario", "model", "policy"])
    base = paths.xs("down", level="policy")
    effects = []
    for policy in FEE_LIMITS:
        difference = paths.xs(policy, level="policy").sub(base).dropna()
        effects.append(difference.assign(policy=policy, direct_fee=difference["net_path"] - difference["gross_path"]))
    return pd.concat(effects).reset_index()


def write_report(overview, limits, intervals, metrics, decomposition):
    summary = overview.loc[overview["scenario"].eq("base")]
    control = limits.loc[limits["scenario"].eq("base")]
    rows = "\n".join(f"| {SAMPLES[r.sample]} | {MODELS[r.model]} | {POLICIES[r.policy]} | "
                     f"{r.on_day_cash_reduction:+.2%} | {r.target_error_reduction:+.2%} | {r.cash_improved_months}/12 | "
                     f"{r.mean_cash_before:.2%} → {r.mean_cash_after:.2%} | {r.return_before:.2%} → {r.return_after:.2%} |"
                     for r in summary.itertuples())
    other = "\n".join(f"| {SAMPLES[r.sample]} | {MODELS[r.model]} | {SCENARIOS[r.scenario][0] / 10000:.0f} 万元 | "
                      f"{SCENARIOS[r.scenario][1]} bp | {POLICIES[r.policy]} | {r.on_day_cash_reduction:+.2%} | "
                      f"{r.return_after - r.return_before:+.2%} |" for r in overview.loc[~overview["scenario"].eq("base")].itertuples())
    structural = "\n".join(f"| {SAMPLES[r.sample]} | {MODELS[r.model]} | {r.sub_lot_fraction:.2%} | {r.raw_coverage_min:.1%} |"
                           for r in control.itertuples())
    attribution = "\n".join(f"| {SAMPLES[r.sample]} | {MODELS[r.model]} | {POLICIES[r.policy]} | {r.cash_exposure_proxy:+.2%} | "
                            f"{r.mean:+.2%} | [{r.lower:+.2%}, {r.upper:+.2%}] |"
                            for r in intervals.loc[intervals["scenario"].eq("base") & ~intervals["policy"].isin(["fee_25", "fee_45"])].itertuples())
    maintained = metrics.pivot(index=["sample", "scenario", "model"], columns="policy",
                               values=["total_return", "deals", "cash_fees", "mean_cash"])
    changes = maintained.xs("fee_band", level=1, axis=1) - maintained.xs("down", level=1, axis=1)
    maintenance = "\n".join(f"| {SAMPLES[sample]} | {MODELS[model]} | {SCENARIOS[case][0] / 10000:.0f} 万元 | {SCENARIOS[case][1]} bp | "
                             f"{r['deals']:+.0f} | {r['cash_fees']:+.0f} | {r['mean_cash']:+.2%} | {r['total_return']:+.2%} |"
                             for (sample, case, model), r in changes.iterrows())
    plain = summary.assign(increment=lambda f: f.return_after - f.return_before)
    recap = plain.groupby("policy").agg(cash_gain=("on_day_cash_reduction", "median"), return_gain=("increment", "median"),
                                         winning=("increment", lambda s: int(s.gt(1e-10).sum())))
    fee_base = changes.xs("base", level="scenario")
    fee_wins = int(fee_base["total_return"].gt(1e-10).sum())
    sensitivity = decomposition.loc[decomposition["scenario"].isin(["base", "stress"])].groupby(["scenario", "policy"])
    sensitivity = sensitivity.agg(net=("net_path", "median"), path=("gross_path", "median"), fee=("direct_fee", "median"),
                                  wins=("net_path", lambda s: int(s.gt(1e-10).sum())))
    threshold = "\n".join(f"| {SCENARIOS[case][1]} bp | {FEE_LIMITS[policy]} bp | {r.net:+.2%} | {r.fee:+.2%} | "
                            f"{r.path:+.2%} | {int(r.wins)}/9 |" for (case, policy), r in sensitivity.iterrows())
    REPORT.write_text(f"""# A 股小账户整手下单实验

固定上一轮的下行波动配权、分散排名和动态增强信号。比较大盘 2025、大盘 2026、中盘 2026 三段历史，各自从年初现金开始，月份和卖单逻辑一致。2026 年截至 12 月 25 日。大盘 2026 使用已有分钟行情的第一档时间窗开盘价，其余两段使用新下载的 BaoStock 日线不复权开盘价。各段只有 12 个调仓批次，属于历史实现检验。

在 10 万元和单边 5 基点滑点下，目标内补单释放现金的中位数为 {recap.at['recycle', 'cash_gain']:.2%}，闭环年度净收益差中位数为 {recap.at['recycle', 'return_gain']:+.2%}，9 项中有 {recap.at['recycle', 'winning']} 项提高收益。小幅越过目标补单的对应值为 {recap.at['bounded', 'cash_gain']:.2%}、{recap.at['bounded', 'return_gain']:+.2%} 和 {recap.at['bounded', 'winning']} 项。存量小单费用门槛的费用差中位数为 {fee_base['cash_fees'].median():+.0f} 元，9 项有 {fee_wins} 项提高收益。

![同状态现金释放和闭环净收益](lot_execution.png)

## 三种整手规则

- 原实现先按现金和费用同比例缩小连续金额，再向下取成 100 股的倍数。
- 目标内补单用剩余现金重算下一手的本金和边际费用。在仍低于目标的订单中，按每占用一元资金能缩小多少平方偏差排序。
- 小幅越过目标补单允许买后金额最多越过目标资产的 0.5 个百分点，且这一手必须进一步接近目标；动态增强仍用开盘估值的 6% 单股上限限制新增整手。资金或目标偏差条件不满足时停止补单。

卖单优先，买单手续费按合并后订单计算。缺原始价格的订单沿用跳过逻辑。整手用于约束模拟成交金额，复权价格用于持仓记账。这里未建模盘口排队、实际分红过户或逐笔成交。[上交所交易规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml) · [深交所交易单位说明](https://investor.szse.cn/institute/rules/t20230706_601604.html)

## 10 万元账户，单边 5 基点滑点

同状态结果是在原实现的持仓路径上，用同一订单和卖出后的现金做三种计算。正值表示现金占比或目标权重误差降低，单位为组合资产的百分点。目标权重误差计入股票和现金两个方向，取绝对权重差之和的一半。闭环结果让各规则的成交进入后续持仓，因此会产生新的目标订单。

| 股票池及年份 | 模型 | 实现 | 同状态现金减少 | 同状态目标误差减少 | 减少现金月份 | 闭环平均现金 | 闭环年度净收益 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
{rows}

## 不足一手与资金压力

不足一手金额按原路径上有价格、可尝试买入的计划金额计算。严格目标内允许每只股票拿到其目标金额以内的整手，因此这部分金额只能等待下一次订单，或由明确允许的小幅越过目标处理。

| 股票池及年份 | 模型 | 不足一手买单金额占比 | 最低原价覆盖 |
| --- | --- | ---: | ---: |
{structural}

| 股票池及年份 | 模型 | 初始资金 | 单边滑点 | 实现 | 同状态现金减少 | 闭环年度净收益差 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
{other}

## 反向对照，给存量小单设置费用门槛

先按原规则取整。对于仍有仓位且本期仍入选的股票，若该笔调整的模拟费用超过实际可下单金额的 35 基点，则当日跳过该笔。开新仓、清仓保持原规则。卖单检查在释放现金前，买单检查在分配现金取整后，所留现金继续持有。35 基点是用于验证的固定阈值。

| 股票池及年份 | 模型 | 初始资金 | 单边滑点 | 成交笔数差 | 费用差（元） | 平均现金差 | 年度净收益差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{maintenance}

在 10 万元组分别用 25、35 和 45 基点门槛验证参数敏感度。对各规则实际生成的持仓路径，把每日模拟交易费用按前日净值加回当日收益，再复利。原净收益差减去加回后的路径差，记为直接费用贡献。加回交易费用没有重新生成持仓，因此路径差还包括现金和后续持仓变化。下表分别取中位数。

| 单边滑点 | 存量订单费用门槛 | 年度净收益差 | 直接费用贡献 | 持仓路径差 | 净收益改善 |
| ---: | ---: | ---: | ---: | ---: | ---: |
{threshold}

## 收益差和总仓位变化

以相关 ETF 日净值增长率乘以上一日股票仓位的差值，粗估增加股票暴露的贡献。该数为日贡献相加，调仓日盘内仓位变动和股票选择均未从中精确分离。每段对月度收益差作三个月区块重抽样，置信区间未经多项比较校正。

| 股票池及年份 | 模型 | 实现 | 股票暴露贡献近似 | 月均净收益差 | 95% 区间 |
| --- | --- | --- | ---: | ---: | ---: |
{attribution}

运行 `python scripts/run_lot_execution.py`。相同状态的调仓记录与闭环净值写入 `reports/local/lot_execution/`。
""", encoding="utf-8")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    large, _ = load_bars(config)
    event = conversion_parameters(config, large)
    large, large_index = extend_quotes(large, event[0])
    mid, mid_index = midcap_bars()
    groups = {"large": (large, large_index, event), "mid": (mid, mid_index, None)}
    all_metrics, all_audits, all_intervals, all_daily = [], [], [], []
    with threadpool_limits(1):
        prepared = {}
        for code, (bars, market, event) in groups.items():
            fixed, adaptive, calendar, _ = make_schedules(bars, market, event, config)
            sizing, *_ = risk_inputs(bars, market, calendar)
            signals = calendar.set_index("execution")["signal"].reindex(fixed.keys())
            prepared[code] = fixed, adaptive, sizing, risk_snapshots(bars, market, signals)
        for sample in SAMPLES:
            code = sample.split("_")[0]
            metrics, audits, intervals, daily = study(sample, *groups[code], prepared[code], config, settings)
            all_metrics.extend(metrics)
            all_audits.extend(audits)
            all_intervals.extend(intervals)
            all_daily.extend(daily)
            print(f"Completed {sample}", flush=True)
    metrics, audits, intervals = pd.DataFrame(all_metrics), pd.DataFrame(all_audits), pd.DataFrame(all_intervals)
    summary, limits = rollup(metrics, audits)
    daily = pd.concat(all_daily)
    decomposition = fee_decomposition(daily)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {"metrics": metrics, "orders": audits, "paired": intervals, "summary": summary,
                        "limits": limits, "fee_decomposition": decomposition}.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    daily.to_csv(OUTPUT / "daily.csv", index_label="date")
    plot_outcomes(summary)
    write_report(summary, limits, intervals, metrics, decomposition)
    print(summary.query("scenario == 'base'")[['sample', 'model', 'policy', 'on_day_cash_reduction', 'target_error_reduction',
                                                  'return_before', 'return_after']].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
