"""Audit stock selection, bounded exit retries and evidence-weighted factor scores."""
from statistics import median

import numpy as np
import pandas as pd

from paper_adaptive import adaptive_schedule
from paper_construction import cash_exposure_proxy
from paper_data import PAPER_OUTPUT as OUTPUT, month_end_sessions, previous_month_signal, session_quotes, write_paper_json
from paper_research import SAMPLES, SLIPPAGES, sample_data, study_states
from paper_strategy import CAPITAL, advance, book_stats, date_ranks, factor_inputs, matched_control, queue_targets, targets_for


SEEDS = tuple(f'control_{number:02d}' for number in range(1, 33))


def summarize(daily):
    stats = book_stats(daily, ())
    pnl = {key: sum(row['pnl'][key] for row in daily) / CAPITAL for key in ('overnight', 'intraday', 'fees')}
    return {'net': stats['return'], 'drawdown': stats['drawdown'], 'cash': stats['mean_cash'],
            'turnover': stats['turnover'], **pnl}


def exposure_path(daily):
    nav = np.array([CAPITAL, *(row['nav'] for row in daily)])
    cash = np.array([CAPITAL, *(row['cash'] for row in daily)])
    return nav[1:] / nav[:-1] - 1, cash[:-1] / nav[:-1]


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    inputs = factor_inputs(adjusted, market)
    adaptive_scores, weights = adaptive_schedule(adjusted, market.index, inputs)
    dates = market.loc[sample[-4:]].index
    index_returns = market.pct_change(fill_method=None).reindex(dates).fillna(0.).to_numpy()
    executions = dict.fromkeys(('candidate', 'retry_exit', 'adaptive', *SEEDS))
    executions['retry_exit'] = 'retry_exit'
    states = study_states(str(dates[0].date()), 'strategy_review', executions)
    forced = dict.fromkeys(SLIPPAGES, 0)
    month_ends = month_end_sessions(dates)
    for day in dates:
        label = str(day.date())
        ranks = date_ranks(inputs, day, previous_month_signal(day, market.index)) if day in month_ends else None
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        for slip, state in states.items():
            before = state['books']['candidate']['targets']
            advance(state, label, raws, adjs, ranks, target_books={'candidate', 'retry_exit'})
            if ranks is None:
                continue
            use_adaptive = day in weights and weights[day]['evidence_months'] >= 6
            scores = adaptive_scores[day] if use_adaptive else ranks[0]
            tilt = targets_for('adaptive', state['books']['adaptive'], scores, ranks[1])
            queue_targets(state, 'adaptive', label, tilt, raws, adjs)
            after = state['books']['candidate']['targets']
            replacements = len(set(after) - set(before))
            for seed in SEEDS:
                previous = state['books'][seed]['targets']
                target = matched_control(ranks[0].index, previous, replacements, label, seed=seed)
                forced[slip] += int(len(set(target) - set(previous)) != replacements)
                queue_targets(state, seed, label, target, raws, adjs)

    rows, individual = [], []
    for slip, state in states.items():
        daily = {name: [row['books'][name] for row in state['history']] for name in executions}
        base, retry, adaptive = (summarize(daily[name]) for name in ('candidate', 'retry_exit', 'adaptive'))
        base_return, base_cash = exposure_path(daily['candidate'])
        controls = []
        for seed in SEEDS:
            return_path, cash_path = exposure_path(daily[seed])
            gap = float(np.sum(base_return - return_path))
            cash_effect = float(np.sum(cash_exposure_proxy(cash_path, base_cash, index_returns)))
            controls.append({'sample': sample, 'slippage': slip, 'seed': seed, **summarize(daily[seed]),
                             'base_daily_gap': gap, 'base_cash_effect': cash_effect, 'base_residual': gap - cash_effect})
        individual.extend(controls)
        profits = np.array([control['net'] for control in controls])
        low, center, high = np.quantile(profits, [.10, .50, .90])
        retries = [order for order in state['orders'] if order['book'] == 'retry_exit' and order.get('retried')]
        rows.append({
            'sample': sample, 'stage': 'review' if sample.endswith('2026') else 'selection', 'slippage': slip,
            'base': base, 'retry': retry, 'adaptive': adaptive, 'retry_attempts': len(retries),
            'retry_filled': sum(order['filled'] > 0 for order in retries),
            'control_low': float(low), 'control_center': float(center), 'control_high': float(high),
            'control_rank': float((np.count_nonzero(profits < base['net']) +
                                   .5 * np.count_nonzero(profits == base['net'])) / len(profits)),
            'control_cash': median(control['cash'] for control in controls),
            'control_turnover': median(control['turnover'] for control in controls),
            'control_gap': median(control['base_daily_gap'] for control in controls),
            'control_cash_proxy': median(control['base_cash_effect'] for control in controls),
            'control_residual': median(control['base_residual'] for control in controls),
            'forced_replacements': forced[slip],
        })
    used_weights = [{'sample': sample, **record} for day, record in weights.items() if day in month_ends]
    return rows, individual, used_weights


def decision(rows, candidate):
    development = [row[candidate]['net'] - row['base']['net'] for row in rows
                   if row['stage'] == 'selection' and row['slippage'] == 20]
    review = [row for row in rows if row['stage'] == 'review']
    checks = {(row['sample'], row['slippage']) for row in review}
    if len(development) != 4 or checks != {(sample, slip) for sample in ('large_2026', 'mid_2026') for slip in SLIPPAGES}:
        raise ValueError('The predeclared development and review cases are required')
    advantage = median(development)
    approved = advantage >= 0 and all(
        row[candidate]['net'] > row['base']['net'] and row[candidate]['drawdown'] >= row['base']['drawdown'] - .005
        for row in review
    )
    return {'development_difference': advantage, 'passed': approved}


def main():
    results, controls, signals = [], [], []
    for sample in SAMPLES:
        rows, individual, weights = replay(sample)
        results.extend(rows)
        controls.extend(individual)
        signals.extend(weights)
        for row in rows:
            print(f"{sample} {row['slippage']:2d} bp | {row['base']['net']:+.2%} vs "
                  f"{row['control_center']:+.2%} | rank {row['control_rank']:.1%} | "
                  f"exit retry {row['retry_filled']}/{row['retry_attempts']} "
                  f"({row['retry']['net'] - row['base']['net']:+.2%}) | "
                  f"adaptive {row['adaptive']['net']:+.2%}", flush=True)
    result = {'controls_per_case': len(SEEDS), 'results': results,
              'decision': {key: decision(results, key) for key in ('retry', 'adaptive')}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.json_normalize(results, sep='_').to_csv(OUTPUT / 'strategy_review.csv', index=False)
    pd.DataFrame(controls).to_csv(OUTPUT / 'strategy_review_controls.csv', index=False)
    pd.DataFrame(signals).to_csv(OUTPUT / 'strategy_review_weights.csv', index=False)
    write_paper_json(OUTPUT / 'strategy_review.json', result)
    print(result['decision'], flush=True)


if __name__ == '__main__':
    main()
