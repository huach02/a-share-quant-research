"""Compare portfolio construction choices with the current paper execution model."""
import json

import numpy as np
import pandas as pd

from paper_construction import bounded_risk_weights, cash_exposure_proxy, lot_aware_targets, risk_inputs, target_risk
from paper_data import PAPER_OUTPUT as OUTPUT, month_end_sessions, previous_month_signal, session_quotes, write_paper_json
from paper_research import SAMPLES, sample_data, study_states
from paper_strategy import (CAPITAL, EXPOSURE, NAME_COUNT, RETAIN_RANK, advance, book_stats, date_ranks,
                            factor_inputs, queue_targets)


MODES = {'baseline': '等权量价', 'downside_mix': '同目标股下行协方差配权', 'lot_aware': '整手可成交性选股'}
BOOK_KEYS = {'baseline': 'candidate', 'downside_mix': 'downside_mix', 'lot_aware': 'lot_aware'}


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    rank_inputs = factor_inputs(adjusted, market)
    risk = risk_inputs(adjusted, market)
    dates = market.loc[sample[-4:]].index
    states = study_states(str(dates[0].date()), 'construction_research', dict.fromkeys(BOOK_KEYS.values()))
    diagnostics = []
    month_ends = month_end_sessions(dates)
    for day in dates:
        ranks = date_ranks(rank_inputs, day, previous_month_signal(day, market.index)) if day in month_ends else None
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
    benchmark = market.pct_change(fill_method=None).reindex(dates).fillna(0.)
    for slip, state in states.items():
        daily = {name: [point['books'][key] for point in state['history']] for name, key in BOOK_KEYS.items()}
        base = pd.DataFrame(daily['baseline'], index=dates)
        for name, key in BOOK_KEYS.items():
            leg = pd.DataFrame(daily[name], index=dates)
            stats = book_stats(daily[name], [row for row in state['orders'] if row['book'] == key])
            rows.append(measure(sample, slip, name, leg, stats))
            if name != 'baseline':
                differences.append(attribution(sample, slip, name, leg, base, benchmark))
    return rows, differences, diagnostics


def measure(sample, slip, name, daily, stats):
    wealth = pd.Series([CAPITAL, *daily.nav])
    returns = wealth.pct_change(fill_method=None).dropna().to_numpy()
    return {'sample': sample, 'stage': 'review' if sample.endswith('2026') else 'development',
            'slippage': slip, 'strategy': name, 'net': stats['return'], 'drawdown': stats['drawdown'],
            'cash': stats['mean_cash'], 'turnover': stats['turnover'],
            'volatility': float(np.std(returns, ddof=1) * np.sqrt(252)), 'positions': float(daily.positions.mean()),
            'fees': stats['fees']}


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
    write_paper_json(OUTPUT / 'construction_study.json', study)
    print(json.dumps(study['decision'], ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
