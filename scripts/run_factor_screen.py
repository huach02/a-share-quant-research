"""Screen factor and frequency choices using dated cash-cost scenarios."""
import json

import pandas as pd

from additional_factors import make_additional_features
from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, factor_scores, load_bars, make_features, ranked_features
from run_rebalance_comparison import comparison_dates
from run_research import performance
from trading_costs import TradingCosts


SETTINGS = ROOT / "configs/frequency_factor_screen.json"
REPORT = ROOT / "reports/frequency_factor_screen.md"
OUTPUT = ROOT / "reports/local/frequency_factor_screen"
FACTORS = {
    "original": "原因子",
    "residual_momentum": "叠加残差动量",
    "volume_pressure": "叠加量价强度",
    "residual_reversal": "叠加五日残差反转",
}
FREQUENCIES = {"monthly": "月频", "fortnightly": "双周", "weekly": "周频"}


def make_schedules(bars, index, research):
    dates = comparison_dates(index.index, research)
    dates["fortnightly"] = dates["weekly"].iloc[::2]
    original = make_features(bars, index)
    additional = make_additional_features(bars, index)
    signals = {}
    for signal, execution in pd.concat(dates.values()).drop_duplicates().itertuples(index=False, name=None):
        ranks = ranked_features(original, signal)
        base = factor_scores(ranks)
        values = pd.DataFrame({code: additional[code].loc[signal] for code in ranks.index}).T
        new_ranks = values.rank(pct=True).sub(0.5).fillna(0.0)
        candidates = {factor: (2 * base + new_ranks[factor]) / 3 for factor in FACTORS if factor != "original"}
        signals[execution] = {"original": base, **candidates}
    return {(frequency, factor): {day: signals[day][factor] for day in table["execution"]}
            for frequency, table in dates.items() for factor in FACTORS}


def run_scenario(bars, schedules, research, conversion, settings, name, scenario):
    periods = {"selection": (settings["selection_start"], settings["evaluation_start"]),
               "evaluation": (settings["evaluation_start"], None)}
    cash = scenario["initial_cash"]
    costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], scenario["slippage_bps"])
    controls = {**schedules, ("monthly", "equal_weight"): schedules["monthly", "original"]}
    rows = []
    for (frequency, factor), schedule in controls.items():
        daily, _ = simulate(bars, schedule, research, conversion, 0,
                            equal_weight=factor == "equal_weight", initial_cash=cash, trading_costs=costs)
        for period, (start, end) in periods.items():
            fees = daily.loc[daily.index >= start, "fees"]
            if end is not None:
                fees = fees.loc[fees.index < end]
            rows.append({"scenario": name, "period": period, "frequency": frequency, "factor": factor,
                         "paid_cost": fees.sum(), **performance(daily, start, end)})
    return rows


def write_report(metrics, settings):
    indexed = metrics.set_index(["scenario", "period", "frequency", "factor"]).sort_index()
    rows = []
    winners = []
    for scenario, terms in settings["scenarios"].items():
        selected = indexed.loc[(scenario, "selection")]
        chosen = selected.drop(index=("monthly", "equal_weight")).sort_values("total_return", ascending=False).iloc[0]
        frequency, factor = chosen.name
        evaluation = indexed.loc[(scenario, "evaluation", frequency, factor)]
        benchmark = indexed.loc[(scenario, "evaluation", "monthly", "equal_weight")]
        control = indexed.loc[(scenario, "evaluation", "monthly", "original")]
        winners.append(f"| {scenario} | {terms['initial_cash']:,.0f} | {terms['slippage_bps']} | "
                       f"{FREQUENCIES[frequency]} · {FACTORS[factor]} | {chosen.total_return:.2%} | "
                       f"{evaluation.total_return:.2%} | {control.total_return:.2%} | {benchmark.total_return:.2%} |")

    selection = indexed.loc[("base", "selection")]
    evaluation = indexed.loc[("base", "evaluation")]
    for frequency, frequency_label in FREQUENCIES.items():
        for factor, label in FACTORS.items():
            first = selection.loc[(frequency, factor)]
            second = evaluation.loc[(frequency, factor)]
            rows.append(f"| {frequency_label} | {label} | {first.total_return:.2%} | {second.total_return:.2%} | "
                        f"{second.max_drawdown:.2%} | {second.annual_gross_turnover:.2f} | {second.paid_cost:,.0f} |")

    winner_rows = "\n".join(winners)
    matrix_rows = "\n".join(rows)
    REPORT.write_text(f"""# A 股因子与调仓频率筛选

以 {settings['selection_start']} 至 {settings['evaluation_start']} 前的扣费累计收益筛选预先固定的候选。选定后在 {settings['evaluation_start']} 起的历史区间复核，不按复核收益重新挑选。复核区间已用于此前的原策略分析，后续仍需新增样本检验。

## 成本与执行

模型假设含规费佣金为单边 {settings['commission_bps']} 个基点，每笔最低 {settings['minimum_commission']} 元。沪深股票过户费双向计提，2022 年 4 月 29 日前为 0.2 个基点，之后 0.1 个基点。卖出印花税在 2023 年 8 月 28 日前为 10 个基点，之后 5 个基点。每边另计表中的滑点。情景参数可在 `configs/frequency_factor_screen.json` 替换为交割单费率。模拟成本以成交名义金额估计。 [印花税调整](https://www.mof.gov.cn/jrttts/202308/t20230828_3904235.htm) · [过户费调整](https://jrj.wuhan.gov.cn/ynzx_57/xwzx/202204/t20220429_1964160.shtml) · [券商收费口径](https://www.guosen.com.cn/gs/about_guosen/public_inform_fwgs.html)

固定原历史股票池、等权目标持有 10 只和前 15 名保留规则。收盘计算因子，下一交易期开盘尝试执行。双周从共同起点起每两个周频调仓信号取一次。所有组合跳过目标与现有持仓差额小于组合净值 {settings['minimum_weight_change']:.1%} 的订单。期初资金相同，按月等权持有当期原始特征完整的同池股票作为对照。持仓以可分割复权单位模拟，开盘成交和滑点是近似。整手约束还需未复权报价和申报规则，开盘成交容量需核对更细的行情记录。

## 各成本情景在筛选期选出的组合

| 情景 | 初始资金（元） | 单边滑点（基点） | 筛选出的组合 | 筛选期净收益 | 复核净收益 | 原月频复核 | 同池等权复核 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
{winner_rows}

## 基准情景下的 12 组对照

每项新信号按横截面排名，权重为三分之一，其余三分之二沿用原因子，缺失的新信号取中性。残差动量用历史 Beta 扣除市场影响后，累计约五个月的残差收益并跳过最近约一月。量价强度看最近 20 个交易日的收盘区间位置，并按相对成交量加权。五日残差反转测试近五日相对市场的弱势能否回补。每项单独叠加，便于与同频原因子对照。

| 调仓 | 因子 | 筛选期净收益 | 复核净收益 | 复核最大回撤 | 复核年化双边换手（倍） | 复核累计模拟成本（元） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{matrix_rows}

净收益按各段期初净值重新归一，复核期延续前段持仓。模拟成本包括佣金、税费和滑点。筛选仅覆盖表中的组合，历史胜出结果用于确定独立复核的候选。进一步检验盈利质量与估值需要补充带披露日期的财务数据。

复现命令 `python scripts/run_factor_screen.py`。结构化结果位于 `reports/local/frequency_factor_screen/metrics.csv`。
""", encoding="utf-8")


def main():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    research = json.loads(CONFIG.read_text(encoding="utf-8"))
    research["evaluation_start"] = settings["selection_start"]
    research["minimum_weight_change"] = settings["minimum_weight_change"]
    bars, index = load_bars(research)
    conversion = conversion_parameters(research, bars)
    schedules = make_schedules(bars, index, research)
    metrics = pd.DataFrame([row for name, scenario in settings["scenarios"].items()
                            for row in run_scenario(bars, schedules, research, conversion, settings, name, scenario)])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    write_report(metrics, settings)
    print(metrics.loc[metrics["scenario"].eq("base"),
                      ["period", "frequency", "factor", "total_return", "annual_gross_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
