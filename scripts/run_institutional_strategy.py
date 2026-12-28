"""Test public index-enhancement principles in the archived A-share cohorts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import re
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from active_overlay import compact_target, completed_ic_weights, optimize_target, rank_tilt, risk_snapshots
from additional_factors import make_additional_features
from download_fundamental_inputs import END, HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION, manifest
from download_intraday_cohort import CACHE as MINUTE_CACHE
from download_panel import CONFIG, ROOT
from intraday_research_data import load_minute_panel
from portfolio import blend_weights, select_weights, simulate
from research_panel import conversion_parameters, factor_scores, load_bars, make_features, ranked_features
from run_2027_daily_variants import smooth_signals
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_fundamental_transfer import midcap_bars
from run_portfolio_refinement import COHORTS, RANGES, aggregate_accounts, risk_inputs
from run_rebalance_comparison import comparison_dates
from run_research import paired_interval, performance
from trading_costs import TradingCosts


OUTPUT = ROOT / "reports/local/institutional_strategy"
REPORT = ROOT / "reports/institutional_strategy.md"
CHART = REPORT.with_suffix(".png")
ETF_CACHE = ROOT / "data/raw/institutional_etfs/nav"
ETFS = ("510300", "510500")
NAMES = {"pool": "同池等权", "core": "原集中量价", "downside": "上一版下行波动配权", "tilt": "分散按排名倾斜",
         "risk": "风险约束", "cost": "风险约束加换手惩罚", "adaptive": "换手惩罚加动态因子",
         "compact": "16只贝塔分层加保留", "compact_refresh": "16只贝塔分层重新选股",
         "hybrid": "下行配权与增强各半"}
SCENARIOS = {"base": (100_000, 5), "stress": (100_000, 15), "scale": (1_000_000, 5)}
PRIORS = pd.Series({"trend": 2 / 9, "reversal": 2 / 9, "defense": 2 / 9, "pressure": 1 / 3})


def download_etfs():
    ETF_CACHE.mkdir(parents=True, exist_ok=True)
    paths = []
    for code in ETFS:
        path = ETF_CACHE / f"fund_{code}_nav.csv"
        if not path.exists():
            request = Request(f"https://fund.eastmoney.com/pingzhongdata/{code}.js", headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=12) as reply:
                payload = reply.read().decode("utf-8-sig")
            match = re.search(r"var\s+Data_netWorthTrend\s*=\s*(\[.*?\]);", payload, re.DOTALL)
            if match is None:
                raise ValueError(f"Published NAV growth unavailable for {code}")
            values = pd.DataFrame(json.loads(match[1]))
            dates = pd.to_datetime(values["x"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()
            data = pd.DataFrame({"growth": values["equityReturn"].to_numpy(), "unit_nav": values["y"].to_numpy()}, index=dates)
            data = data.loc["2021-01-01":str(END)]
            if data.empty or data.index[-1] != pd.Timestamp(END) or not data.index.is_unique or data["growth"].isna().any():
                raise ValueError(f"Incomplete published ETF NAV growth for {code}")
            temporary = path.with_suffix(".tmp")
            data.to_csv(temporary, index_label="date")
            temporary.replace(path)
        paths.append(path)
    manifest(ETF_CACHE, paths)


def etf_references(trading):
    hashes = json.loads((ETF_CACHE / "snapshot.json").read_text(encoding="utf-8"))
    resources = {}
    for code in ETFS:
        path = ETF_CACHE / f"fund_{code}_nav.csv"
        if sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError(f"ETF snapshot changed: {path.name}")
        data = pd.read_csv(path, index_col="date", parse_dates=["date"]).reindex(trading)
        growth = pd.to_numeric(data["growth"], errors="raise") / 100
        if growth.isna().any() or growth.abs().gt(.15).any() or data.index[-1] != pd.Timestamp(END):
            raise ValueError(f"Missing or anomalous ETF NAV returns: {code}")
        resources[code] = (1 + growth).cumprod()
    core, mid = (resources[code] for code in ETFS)
    navs = {"large": core, "mid": mid, "third": mid, "combined": (core + 2 * mid) / 3}
    return {cohort: nav.div(nav.shift(1, fill_value=1)).sub(1).rename("ETF") for cohort, nav in navs.items()}


def make_schedules(bars, market, conversion, config):
    history = {**config, "evaluation_start": "2020-05-01"}
    calendar = comparison_dates(market.index, history)["monthly"]
    days = calendar["execution"].tolist()
    features = make_features(bars, market)
    flow = make_additional_features(bars, market)
    opening = pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    fixed, adaptive, labels, audit = {}, {}, [], []
    for i, (signal, day) in enumerate(calendar.itertuples(index=False, name=None)):
        ranked = ranked_features(features, signal)
        volume = pd.Series({code: flow[code].at[signal, "volume_pressure"] for code in ranked.index})
        pressure = volume.rank(pct=True).sub(.5).fillna(0)
        legs = pd.DataFrame({"trend": (ranked["momentum_12_1"] + ranked["momentum_6_1"]) / 2,
                             "reversal": ranked["reversal_1m"], "defense": ranked["low_idio_vol"], "pressure": pressure})
        if day >= pd.Timestamp(config["evaluation_start"]):
            weights, trained_end = completed_ic_weights(pd.DataFrame(labels, columns=["exit", *PRIORS.index]), signal, PRIORS)
            if pd.notna(trained_end) and trained_end > signal:
                raise ValueError("Training read a not-yet-completed return period")
            fixed[day] = (2 * factor_scores(ranked) + pressure) / 3
            adaptive[day] = legs @ weights
            audit.append({"date": day, "signal": signal, "trained_end": trained_end, **weights.to_dict()})
        if i + 1 < len(days):
            exit_day = days[i + 1]
            exit_prices = opening.loc[exit_day].copy()
            if conversion is not None and day < conversion[2] <= exit_day:
                old, new, _, ratio = conversion
                exit_prices[old] = ratio * exit_prices[new]
            outcome = exit_prices.div(opening.loc[day]).sub(1).reindex(ranked.index)
            covered = outcome.notna()
            if covered.sum() >= 18:
                ic = legs.loc[covered].rank().corrwith(outcome.loc[covered].rank())
                labels.append({"exit": exit_day, **ic.to_dict()})
    return smooth_signals(fixed), smooth_signals(adaptive), calendar, pd.DataFrame(audit)


def backtest_cohort(bars, market, conversion, config, settings, minutes=None):
    fixed, adaptive, calendar, fit_audit = make_schedules(bars, market, conversion, config)
    actual_signals = calendar.set_index("execution")["signal"].reindex(fixed.keys())
    exposures = risk_snapshots(bars, market, actual_signals)
    sizing, *_ = risk_inputs(bars, market, calendar)
    results, targets, order_batches, executable = {}, [], [], []
    if minutes is not None:
        lots_at_open = pd.DataFrame({code: frame["first"] * 100 for code, frame in minutes.items()})
    for case, (capital, slippage) in SCENARIOS.items():
        trading_costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], slippage)
        for name in NAMES:
            intents = [] if minutes is not None and case != "stress" else None
            record_target = True
            legacy_names = set()

            def target(day, scores, previous):
                penalty = 0 if name == "risk" else .016
                weights, trace = optimize_target(scores, previous, exposures[day], penalty)
                if record_target and name != "hybrid":
                    targets.append({"date": day, "scenario": case, "strategy": name, **trace})
                return weights

            def constrained_count(day, scores, previous):
                return compact_target(scores, previous, exposures[day][1], retain=name == "compact")

            def merged(day, scores, previous):
                legacy = select_weights(fixed[day], previous.reindex(list(legacy_names)), config["target_names"], config["retain_rank"])
                legacy_names.clear()
                legacy_names.update(legacy.index)
                legacy = blend_weights(legacy, sizing[day])
                return .5 * legacy.add(target(day, scores, previous), fill_value=0)

            rules = {"tilt": rank_tilt, "risk": target, "cost": target, "adaptive": target,
                     "compact": constrained_count, "compact_refresh": constrained_count, "hybrid": merged}
            chosen = rules.get(name)
            schedule = adaptive if name in ("adaptive", "hybrid") else fixed
            results[case, name], _ = simulate(bars, schedule, config, conversion, 0,
                                             initial_cash=capital, trading_costs=trading_costs, equal_weight=name == "pool",
                                             sizing=sizing if name == "downside" else None, target_rule=chosen, intents=intents)
            if intents:
                order_batches.append(pd.DataFrame(intents).assign(strategy=name, scenario=case))
            if minutes is None or case == "stress":
                continue
            record_target = False
            fresh = {day: scores for day, scores in schedule.items() if day.year == 2026}
            for rounded in (False, True):
                legacy_names.clear()
                daily, fills = simulate(bars, fresh, config, conversion, 0, initial_cash=capital, trading_costs=trading_costs,
                                        equal_weight=name == "pool", sizing=sizing if name == "downside" else None,
                                        target_rule=chosen, lot_values=lots_at_open if rounded else None)
                executable.append({"scenario": case, "strategy": name, "rounded": rounded, "orders": len(fills),
                                   **performance(daily, "2026-01-01")})
    return results, pd.DataFrame(targets), fit_audit, order_batches, executable


def relative_metrics(candidate, reference, start, end):
    joined = pd.concat([candidate.rename("strategy"), reference.rename("reference")], axis=1).loc[start:]
    if end:
        joined = joined.loc[joined.index < pd.Timestamp(end)]
    if joined.isna().any().any() or joined.empty:
        raise ValueError("Incomplete reference prices")
    active = joined["strategy"] - joined["reference"]
    relative = (1 + joined["strategy"]).div(1 + joined["reference"]).cumprod()
    te = active.std() * np.sqrt(252)
    return {"excess_annual": relative.iat[-1] ** (252 / len(relative)) - 1,
            "tracking_error": te, "information_ratio": 252 * active.mean() / te if te > 0 else np.nan,
            "excess_drawdown": (relative / relative.cummax().clip(lower=1) - 1).min()}


def minute_sample(large):
    bridge = MINUTE_CACHE / "snapshot_bridge_2026.json"
    hashes = json.loads((MINUTE_CACHE / "snapshot_2026_2026.json").read_text(encoding="utf-8"))["sha256"]
    if bridge.exists():
        hashes.update(json.loads(bridge.read_text(encoding="utf-8")))
    files = [MINUTE_CACHE / name for name, digest in hashes.items() if sha256((MINUTE_CACHE / name).read_bytes()).hexdigest() == digest]
    return load_minute_panel(large, files)


def lot_diagnostic(batches, minutes):
    orders = pd.concat(batches, ignore_index=True)
    orders = orders.loc[orders["date"].dt.year.eq(2026) & orders["quantity"].gt(0)].copy()
    orders["notional"] = orders["quantity"] * orders["previous_close"]
    orders["raw_close"] = [minutes[row.code].at[row.date, "previous"] for row in orders.itertuples()]
    orders["covered_value"] = orders["notional"].where(orders["raw_close"].gt(0), 0)
    orders["lot_value"] = (orders["notional"] / (100 * orders["raw_close"])).floordiv(1).mul(100 * orders["raw_close"])
    orders["sub_lot"] = orders["lot_value"].eq(0)
    grouped = orders.groupby(["scenario", "strategy"])
    lots = grouped[["notional", "covered_value", "lot_value", "sub_lot"]].sum()
    lots["priced_orders"] = grouped["raw_close"].count()
    lots["value_coverage"] = lots["covered_value"] / lots["notional"]
    lots["round_loss"] = 1 - lots["lot_value"] / lots["covered_value"]
    return lots.reset_index()


def measures(runs, references):
    entries = []
    for cohort, results in runs.items():
        for (case, name), frame in results.items():
            reference = results[case, "pool"]["return"]
            for period, (start, end) in RANGES.items():
                stats = performance(frame, start, end)
                relative = relative_metrics(frame["return"], reference, start, end)
                etf = relative_metrics(frame["return"], references[cohort], start, end)
                entries.append({"cohort": cohort, "scenario": case, "strategy": name, "period": period,
                                **stats, **relative, "etf_excess_annual": etf["excess_annual"],
                                "etf_tracking_error": etf["tracking_error"], "etf_ir": etf["information_ratio"]})
    return pd.DataFrame(entries)


def plot_results(combined, executable):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, cash_ax) = plt.subplots(2, 1, figsize=(10, 6.7), layout="constrained")
    reference = combined["base", "pool"]["return"].add(1)
    colors = {"downside": "#65758A", "adaptive": "#107D70", "hybrid": "#A75A33"}
    for model, color in colors.items():
        excess = combined["base", model]["return"].add(1).div(reference).cumprod().sub(1)
        ax.plot(excess.index, excess, color=color, label=NAMES[model], lw=1.6)
    ax.axhline(0, color="#AAB3C0", lw=.8)
    ax.axvline(pd.Timestamp("2026-01-01"), color="#AAB3C0", ls="--", lw=.8)
    ax.set_title("三组组合相对同池等权的累计超额", loc="left", pad=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(loc="upper left", ncols=3, frameon=False, fontsize=9)
    ax.set_xticks(pd.date_range("2021-01-01", "2026-01-01", freq="YS"), labels=range(2021, 2027))
    ax.set_xlim(pd.Timestamp("2020-12-11"), reference.index[-1] + pd.Timedelta(days=10))
    models = ["core", "downside", "tilt", "adaptive", "compact", "hybrid"]
    cash = executable.loc[executable["rounded"]].pivot(index="strategy", columns="scenario", values="mean_cash").reindex(models)
    x = np.arange(len(cash))
    cash_ax.bar(x - .18, cash["base"], width=.34, color="#107D70", label="每组 10 万元")
    cash_ax.bar(x + .18, cash["scale"], width=.34, color="#9FAEC0", label="每组 100 万元")
    labels = ["集中量价", "下行配权", "分散排名", "动态增强", "16 只分层", "两种组合各半"]
    cash_ax.set(xticks=x, xticklabels=labels, ylabel="平均现金比例")
    cash_ax.set_title("2026 年大盘组加入整手约束后的现金占比", loc="left", pad=7)
    cash_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cash_ax.legend(loc="upper right", frameon=False)
    for panel in (ax, cash_ax):
        panel.grid(axis="y", alpha=.22)
        panel.set_axisbelow(True)
    fig.savefig(CHART, dpi=165, facecolor="white")
    plt.close(fig)


def write_report(metrics, targets, lots, intervals, executable):
    labels = {**COHORTS, "combined": "三组汇总"}
    entries = {"base": "每组10万元，滑点5bp", "stress": "每组10万元，滑点15bp", "scale": "每组100万元，滑点5bp"}
    table = "\n".join(f"| {entries[r.scenario]} | {r.period} | {NAMES[r.strategy]} | {r.total_return:.2%} | "
                      f"{r.excess_annual:+.2%} | {r.tracking_error:.2%} | {r.information_ratio:.2f} | "
                      f"{r.excess_drawdown:.2%} | {r.etf_excess_annual:+.2%} | {r.annual_gross_turnover:.2f} |"
                      for r in metrics.loc[metrics["cohort"].eq("combined") &
                                          (metrics["scenario"].eq("base") | metrics["period"].isin(["全期", "2026"]))].itertuples())
    folds = "\n".join(f"| {labels[r.cohort]} | {r.period} | {NAMES[r.strategy]} | {r.total_return:.2%} | "
                      f"{r.excess_annual:+.2%} | {r.tracking_error:.2%} | {r.etf_excess_annual:+.2%} |"
                      for r in metrics.loc[metrics["cohort"].ne("combined") & metrics["scenario"].eq("base") &
                                          metrics["period"].isin(["全期", "2026"])].itertuples())
    risk_table = "\n".join(f"| {NAMES[r.strategy]} | {r.target_te:.2%} | {r.target_beta:.3f} | "
                           f"{r.volatility_tilt:.3f} | {r.largest_weight:.2%} | {r.effective_names:.1f} |"
                           for r in targets.loc[targets["scenario"].eq("base")].assign(
                               target_beta=lambda f: f.target_beta.abs(), volatility_tilt=lambda f: f.volatility_tilt.abs()
                           ).groupby("strategy", as_index=False)[["target_te", "target_beta", "volatility_tilt", "largest_weight", "effective_names"]].mean().itertuples())
    lot_table = "\n".join(f"| {entries[r.scenario]} | {NAMES[r.strategy]} | {r.priced_orders:.0f} | {r.value_coverage:.1%} | "
                          f"{r.sub_lot / r.priced_orders:.1%} | {r.round_loss:.1%} |" for r in lots.itertuples())
    paired = "\n".join(f"| {NAMES[r.model]} | {NAMES[r.reference]} | {r.start} | {r.mean:+.2%} | [{r.lower:+.2%}, {r.upper:+.2%}] |"
                       for r in intervals.itertuples())
    orders = "\n".join(f"| {entries[r.scenario]} | {NAMES[r.strategy]} | {'整手' if r.rounded else '可分割'} | "
                       f"{r.total_return:.2%} | {r.max_drawdown:.2%} | {r.mean_cash:.2%} | {r.orders:d} |"
                       for r in executable.itertuples())
    REPORT.write_text(f"""# 私募公开方法在 A 股月频组合中的验证

**研究目标。** 在同样的选股池、资金、交易日和费率下，比较集中选股、分散持仓、相对风险和交易成本约束。三组各 50 只初始股票来自 2019 年公开持仓。回测从 2021 年开始，到 2026 年 12 月 25 日止。这些历史数据都已参与项目研究，结果为探索性复核。

![超额净值和整手现金占比](institutional_strategy.png)

## 公开资料与本项目的对应

| 管理人公开的方法 | 本项目的检验 |
| --- | --- |
| 九坤的指增产品强调对标指数、高分散持仓和低择时依赖 | 原量价的 10 只集中仓与分散倾斜同场比较，目标满仓。[九坤官网](https://www.ubiquant.com/website/about) |
| 衍复公开研究讨论用跟踪误差、信息比率和行业风格暴露衡量增强 | 以同池等权计算超额、跟踪误差和信息比率。用历史协方差限制跟踪风险，再约束相对市场贝塔和波动风格。[衍复研究](https://yanfuinvestments.com/about) |
| 明汯公开产品线描述在统一选股模型上施加不同限制，宽德访谈讨论多个信号频段 | 先固定量价打分观察权重与限制，再用已结束的持有期更新四条信号的权重。[明汯产品页](https://mhfunds.com/products.html) · [宽德访谈](https://www.wizardquant.com/en/blog/%E5%AE%BD%E5%BE%B7%E6%8A%95%E8%B5%84%E5%88%9B%E5%A7%8B%E4%BA%BA%E5%86%AF%E9%91%AB%E5%8D%9A%E5%A3%AB%E4%B8%93%E8%AE%BF%EF%BC%9A%E9%87%8F%E5%8C%96%E8%B6%85%E9%A2%9D%E6%94%B6%E7%9B%8A%E7%9A%84%E5%86%B3) |
| 诚奇官网把交易成本和容量作为重要环节 | 在目标权重里惩罚换手，模拟佣金、税费及滑点，再用不复权价格检查买单是否够一手。[诚奇策略](https://www.cqfunds.com/business/27.html) |

公开资料用于提出假设。这里的因子、阈值、优化器和费用是本项目的研究设定，行业和市值的历史暴露仍待独立的数据支持。

## 五轮对照

1. 量价模型使用中期趋势、一个月反转、低特异波动和量价压力。保留原集中量价与下行波动配权两个版本，同时将相同排名用于全池权重倾斜，拆看分散度的效应。
2. 在分散权重中使用截至信号日的 126 日日收益，协方差向对角矩阵等权收缩。以同日可选股等权为目标参照，单名目标权重上限 6%，估计年化跟踪误差上限 6%，贝塔相对偏差上限 0.10，波动风格偏差上限 0.20 个横截面标准差。单列加入由前收持仓计算的平滑换手惩罚。约束检验针对优化目标，实际成交后的仓位会受跳空和最小调仓额影响。
3. 在相同风控和换手规则下，用最近至多 24 个已完成持有期的 Rank IC，小幅调整四条信号各自的相对权重，每项相对先验的乘数限制在 0.75 至 1.25。数据少于 12 期时采用固定权重。每组均按 5 或 15 基点滑点模拟，再将账户从 10 万元扩至 100 万元检验最低佣金的影响。
4. 针对小账户，把股票按过去 126 日贝塔分成四组。每组选择四只，分组预算随同池占比，组内等权。分别测试每月全部重选、以及已有股票仍在组内前六时优先保留。这里的分组用于控制风格集中度。
5. 固定一半为集中下行配权，一半为动态增强目标，把两个目标合并后在同一个账户净额下单。集中端只在上一期入选且当前仍持有时认定保留资格，增强端按账户前收总持仓计算换手惩罚。风险约束只施加在增强端，再测合并后实际的超额波动和整手可行性。

主对照是同池可交易股月频等权，并按同一套交易成本模拟。另以 510300、510500 ETF 披露的日净值增长率连乘作为宽基参照。初步取得的复权行情在 510500 的 2024 年 5 月除息日出现断点，因此交叉核对净值和分红资料后改用披露增长率。ETF 净值参照未计交易费用，期初按基金日净值涨跌计，模型从首日开盘成交。汇总由一个大盘和两个中盘账户等额起步，资金随净值变化。指数价格、ETF 与本项目股票池的行业和成分不同。信息比率用日超额均值除以日超额波动后年化，年化超额用相对净值计算。[510500 分红拆分资料](https://fundf10.eastmoney.com/fhsp_510500.html) · [510300 净值资料](https://fund.eastmoney.com/510300.html)

| 成本情景 | 区间 | 策略 | 净收益 | 同池年化超额 | 跟踪误差 | 信息比率 | 超额最大回撤 | ETF 年化超额 | 年化双边换手 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

## 换池检验

| 股票池 | 区间 | 策略 | 净收益 | 同池年化超额 | 跟踪误差 | ETF 年化超额 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
{folds}

## 组合目标和买单检查

下表为模拟前目标的月度均值。把预测误差与上表事后实际超额波动一起核对。

| 策略 | 预估跟踪误差 | 贝塔偏离绝对值 | 波动风格偏离绝对值 | 最大单名 | 有效持股数 |
| --- | ---: | ---: | ---: | ---: | ---: |
{risk_table}

将 2026 年大盘账户的拟买单金额除以原始前收盘价并向下取整到 100 股。金额损失为覆盖买单中从原计划金额到整手后的差，筛选并未回灌到日线净值。该检查还需完整订单成交和持续整手持仓回放才能得到可成交净值。[上交所交易规则](https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/c/c_20260424_10816482.shtml) · [深交所交易单位说明](https://investor.szse.cn/institute/rules/t20230706_601604.html)

| 资金情景 | 策略 | 有真实价格买单 | 名义金额覆盖率 | 不足一手订单比例 | 向下取整金额损失 |
| --- | --- | ---: | ---: | ---: | ---: |
{lot_table}

### 整手持仓模拟

2026 年大盘组从现金开始，保留同一信号和费用参数，比较可分割成交和整手约束。按未复权开盘价确定每手金额，缺价当日跳过单笔，买入和部分卖出向下取整。清仓允许卖掉剩余头寸。费用重算，未用现金结转至下一期。持仓继续以复权单位记账，成交仍是日线开盘代理。本段检验交易单位引入的约束，订单簿、真实分红和复权转换需在成交系统核验。

| 资金 | 规则 | 单位 | 2026 净收益 | 最大回撤 | 平均现金 | 实际记账笔数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
{orders}

## 三个月区块配对检验

5 基点滑点下按月计算候选和对照的净收益差。区间未经多项比较校正。

| 候选 | 对照 | 起始年 | 平均月收益差 | 95% 区间 |
| --- | --- | ---: | ---: | ---: |
{paired}

运行 `python scripts/run_institutional_strategy.py --download-etfs` 取 ETF 价格。三组行情和原分钟缓存齐备后运行 `python scripts/run_institutional_strategy.py`，逐日净值、逐期训练日期、目标权重约束和订单检查均写入 `reports/local/institutional_strategy/`。
""", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--download-etfs", action="store_true")
    args = parser.parse_args()
    if args.download_etfs:
        download_etfs()
        return
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    large, _ = load_bars(config)
    large_event = conversion_parameters(config, large)
    large, large_index = extend_quotes(large, large_event[0])
    mid, mid_index = midcap_bars()
    third, third_index = midcap_bars(HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION)
    third_event = conversion_parameters({"conversion": HOLDOUT_CONVERSION}, third, cache=HOLDOUT_CACHE)
    inputs = {"large": (large, large_index, large_event), "mid": (mid, mid_index, None), "third": (third, third_index, third_event)}
    runs, targets, training, lot_orders, lot_replays = {}, [], [], [], []
    raw_minutes = minute_sample(large)
    with threadpool_limits(1):
        for cohort, (bars, market, event) in inputs.items():
            result, target, fit, intents, executable = backtest_cohort(bars, market, event, config, settings,
                                                                       raw_minutes if cohort == "large" else None)
            runs[cohort] = result
            targets.append(target.assign(cohort=cohort))
            training.append(fit.assign(cohort=cohort))
            lot_orders.extend(intents)
            lot_replays.extend(executable)
            print(f"Completed {cohort}", flush=True)
    combined = {key: aggregate_accounts([runs[cohort][key] for cohort in COHORTS]) for key in runs["large"]}
    runs["combined"] = combined
    references = etf_references(combined["base", "pool"].index)
    metrics = measures(runs, references)
    check = [("tilt", "core"), ("risk", "tilt"), ("cost", "risk"), ("adaptive", "cost"), ("cost", "pool"),
             ("adaptive", "pool"), ("compact", "core"), ("compact", "compact_refresh"), ("compact", "pool"),
             ("hybrid", "downside"), ("hybrid", "adaptive"), ("hybrid", "pool")]
    intervals = pd.DataFrame({"model": name, "reference": reference, "start": year,
                              **paired_interval(combined["base", name], combined["base", reference], f"{year}-01-01")}
                             for name, reference in check for year in (2023, 2026))
    lots = lot_diagnostic(lot_orders, raw_minutes)
    executable = pd.DataFrame(lot_replays)
    targets = pd.concat(targets, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in {"metrics": metrics, "targets": targets, "training": pd.concat(training), "lots": lots,
                        "lot_replay": executable, "paired": intervals}.items():
        frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    pd.DataFrame(references).to_csv(OUTPUT / "etf_references.csv", index_label="date")
    pd.concat([frame.assign(cohort=cohort, scenario=case, strategy=name)
               for cohort, result in runs.items() for (case, name), frame in result.items()]).to_csv(OUTPUT / "daily.csv", index_label="date")
    plot_results(combined, executable)
    write_report(metrics, targets, lots, intervals, executable)
    print(metrics.query("cohort == 'combined' and scenario == 'base' and period in ['2026', '全期']")[
        ["strategy", "period", "total_return", "excess_annual", "tracking_error", "annual_gross_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
