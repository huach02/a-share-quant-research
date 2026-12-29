"""Compare portfolio construction choices with the current paper execution model."""
import json

import numpy as np
import pandas as pd

from download_panel import ROOT
from paper_construction import bounded_risk_weights, cash_exposure_proxy, lot_aware_targets, risk_inputs, target_risk
from paper_data import previous_month_signal, session_quotes
from paper_strategy import (CAPITAL, EXPOSURE, NAME_COUNT, RETAIN_RANK, advance, date_ranks, factor_inputs,
                            initial_state, new_account, queue_targets)
from run_frequency_study import SAMPLES, SLIPPAGES, sample_data


OUTPUT = ROOT / 'reports/local/paper'
MODES = {'baseline': '等权量价', 'downside_mix': '同目标股下行协方差配权', 'lot_aware': '整手可成交性选股'}


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    rank_inputs = factor_inputs(adjusted, market)
    risk = risk_inputs(adjusted, market)
    dates = market.index[market.index.year == int(sample[-4:])]
    states = {}
    diagnostics = []
    for slip in SLIPPAGES:
        state = initial_state(str(dates[0].date()), 'construction_research')
        state['books'] = {'candidate': {**new_account(), 'slippage_bps': slip},
                          **{mode: {**new_account(), 'slippage_bps': slip} for mode in MODES if mode != 'baseline'}}
        states[slip] = state
    key_map = {'baseline': 'candidate', 'downside_mix': 'downside_mix', 'lot_aware': 'lot_aware'}

    for pos, day in enumerate(dates):
        month_end = pos + 1 < len(dates) and dates[pos + 1].month != day.month
        ranks = date_ranks(rank_inputs, day, previous_month_signal(day, market.index)) if month_end else None
        label = str(day.date())
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        for slip, state in states.items():
            advance(state, label, raws, adjs, ranks, target_books={'candidate'})
            if ranks is None:
                continue
            equal = pd.Series(state['books']['candidate']['targets'], dtype=float)
            weights, covariance, accepted = bounded_risk_weights(equal, risk, day)
            prices = {code: price[1] for code, price in raws.items() if code in adjs}
            affordable, swaps = lot_aware_targets(ranks[0], state['books']['lot_aware'], prices,
                                                 EXPOSURE, NAME_COUNT, RETAIN_RANK)
            queue_targets(state, 'downside_mix', label, weights.to_dict(), raws, adjs)
            queue_targets(state, 'lot_aware', label, affordable.to_dict(), raws, adjs)
            diagnostics.append({'sample': sample, 'slippage': slip, 'date': label, 'bounds_pass': accepted,
                                'equal_risk': target_risk(equal, covariance), 'bounded_risk': target_risk(weights, covariance),
                                'lot_swaps': swaps})

    rows, differences = [], []
    for slip, state in states.items():
        daily = {name: pd.DataFrame([point['books'][key] for point in state['history']], index=dates)
                 for name, key in key_map.items()}
        benchmark = market.pct_change(fill_method=None).reindex(dates).fillna(0.)
        base = daily['baseline']
        for name, key in key_map.items():
            leg = daily[name]
            rows.append(measure(sample, slip, name, leg, [row for row in state['orders'] if row['book'] == key]))
            if name != 'baseline':
                differences.append(attribution(sample, slip, name, leg, base, benchmark))
    return rows, differences, diagnostics


def measure(sample, slip, name, daily, orders):
    wealth = pd.Series([CAPITAL, *daily.nav])
    returns = wealth.pct_change(fill_method=None).dropna().to_numpy()
    return {'sample': sample, 'stage': 'review' if sample.endswith('2026') else 'development',
            'slippage': slip, 'strategy': name, 'net': float(wealth.iloc[-1] / CAPITAL - 1),
            'drawdown': float((wealth / wealth.cummax() - 1).min()),
            'cash': float((daily.cash / daily.nav).mean()), 'turnover': float(daily.turnover.mean() * 252),
            'volatility': float(np.std(returns, ddof=1) * np.sqrt(252)), 'positions': float(daily.positions.mean()),
            'fees': sum(order['fee'] for order in orders)}


def attribution(sample, slip, name, daily, base, index):
    r_new = daily.nav.div(daily.nav.shift(fill_value=CAPITAL)).sub(1)
    r_old = base.nav.div(base.nav.shift(fill_value=CAPITAL)).sub(1)
    difference = r_new - r_old
    common = cash_exposure_proxy(base.cash.div(base.nav).shift(fill_value=1.),
                                daily.cash.div(daily.nav).shift(fill_value=1.), index)
    monthly = difference.groupby(difference.index.to_period('M')).sum()
    return {'sample': sample, 'slippage': slip, 'strategy': name, 'daily_difference_sum': float(difference.sum()),
            'cash_exposure_proxy': float(common.sum()), 'remainder': float((difference - common).sum()),
            'positive_months': int(monthly.gt(0).sum()), 'months': len(monthly)}


def decision(rows):
    results = pd.DataFrame(rows)
    relative = results.pivot(index=['stage', 'sample', 'slippage'], columns='strategy', values='net')
    relative = relative.sub(relative.baseline, axis=0).drop(columns='baseline')
    development = relative.xs('development', level='stage').xs(20, level='slippage').median()
    picked = development.idxmax()
    review = relative.xs('review', level='stage')[picked]
    if review.size != 4:
        raise ValueError('Both late pools and both cost settings must be evaluated')
    qualified = bool(development[picked] > 0 and review.gt(0).all())
    return {'candidate': picked, 'qualified': qualified, 'development_at_20bp': development.to_dict(),
            'review': review.rename('net_difference').reset_index().to_dict(orient='records')}


def main():
    rows, exposure, diagnostics = [], [], []
    for sample in SAMPLES:
        result, cash, checks = replay(sample)
        print(pd.DataFrame(result)[['sample', 'slippage', 'strategy', 'net', 'drawdown', 'cash',
                                   'turnover', 'fees']].to_string(index=False), flush=True)
        rows.extend(result)
        exposure.extend(cash)
        diagnostics.extend(checks)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / 'construction_study.csv', index=False)
    pd.DataFrame(exposure).to_csv(OUTPUT / 'construction_attribution.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUTPUT / 'construction_targets.csv', index=False)
    study = {'labels': MODES, 'metrics': rows, 'attribution': exposure, 'decision': decision(rows)}
    path = OUTPUT / 'construction_study.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(study, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)
    print(json.dumps(study['decision'], ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
