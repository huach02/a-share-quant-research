"""Audit stock selection, bounded exit retries and evidence-weighted factor scores."""
import json
from statistics import median

import numpy as np
import pandas as pd

from download_panel import ROOT
from paper_adaptive import adaptive_schedule
from paper_construction import cash_exposure_proxy
from paper_data import previous_month_signal, session_quotes
from paper_strategy import (CAPITAL, advance, date_ranks, factor_inputs, initial_state,
                            matched_control, new_account, queue_targets, targets_for)
from run_frequency_study import SAMPLES, SLIPPAGES, sample_data


OUTPUT = ROOT / 'reports/local/paper'
SEEDS = tuple(f'control_{number:02d}' for number in range(1, 33))


def summarize(state, name):
    daily = [row['books'][name] for row in state['history']]
    nav = np.array([CAPITAL, *(row['nav'] for row in daily)])
    pnl = {key: sum(row['pnl'][key] for row in daily) / CAPITAL for key in ('overnight', 'intraday', 'fees')}
    return {'net': float(nav[-1] / CAPITAL - 1), 'drawdown': float((nav / np.maximum.accumulate(nav) - 1).min()),
            'cash': sum(row['cash'] / row['nav'] for row in daily) / len(daily),
            'turnover': sum(row['turnover'] for row in daily) / len(daily) * 252,
            **pnl}


def exposure_path(state, name):
    daily = [row['books'][name] for row in state['history']]
    nav = np.array([CAPITAL, *(row['nav'] for row in daily)])
    cash = np.array([CAPITAL, *(row['cash'] for row in daily)])
    return nav[1:] / nav[:-1] - 1, cash[:-1] / nav[:-1]


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    inputs = factor_inputs(adjusted, market)
    adaptive_scores, weights = adaptive_schedule(adjusted, market.index, inputs)
    dates = market.index[market.index.year == int(sample[-4:])]
    index_returns = market.pct_change(fill_method=None).reindex(dates).fillna(0.).to_numpy()
    states = {}
    for slip in SLIPPAGES:
        state = initial_state(str(dates[0].date()), 'strategy_review')
        state['books'] = {
            name: {**new_account('retry_exit' if name == 'retry_exit' else None), 'slippage_bps': slip}
            for name in ('candidate', 'retry_exit', 'adaptive', *SEEDS)
        }
        states[slip] = state
    forced = dict.fromkeys(SLIPPAGES, 0)
    used_signals = []
    for position, day in enumerate(dates):
        label = str(day.date())
        month_end = position + 1 < len(dates) and dates[position + 1].month != day.month
        ranks = date_ranks(inputs, day, previous_month_signal(day, market.index)) if month_end else None
        if month_end:
            used_signals.append(day)
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        for slip, state in states.items():
            before = state['books']['candidate']['targets']
            advance(state, label, raws, adjs, ranks, target_books={'candidate', 'retry_exit'})
            if ranks is None:
                continue
            if day in adaptive_scores and weights[day]['evidence_months'] >= 6:
                tilt = targets_for('adaptive', state['books']['adaptive'], adaptive_scores[day], ranks[1])
            else:
                tilt = targets_for('adaptive', state['books']['adaptive'], *ranks)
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
        base, retry = (summarize(state, key) for key in ('candidate', 'retry_exit'))
        adaptive = summarize(state, 'adaptive')
        base_return, base_cash = exposure_path(state, 'candidate')
        controls = []
        for seed in SEEDS:
            return_path, cash_path = exposure_path(state, seed)
            gap = float(np.sum(base_return - return_path))
            cash_effect = float(np.sum(cash_exposure_proxy(cash_path, base_cash, index_returns)))
            controls.append({'sample': sample, 'slippage': slip, 'seed': seed, **summarize(state, seed),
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
    used_weights = [{'sample': sample, **weights[day]} for day in used_signals if day in weights]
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
    path = OUTPUT / 'strategy_review.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)
    print(result['decision'], flush=True)


if __name__ == '__main__':
    main()
