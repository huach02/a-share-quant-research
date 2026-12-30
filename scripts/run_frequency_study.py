"""Compare practical rebalance frequencies with the current paper exchange."""
from functools import cache
import json

import pandas as pd

from paper_data import PAPER_OUTPUT as OUTPUT, previous_month_signal, session_quotes, write_paper_json
from paper_frequency import LABELS, cadence_due, checkpoints, prior_week
from paper_research import SAMPLES, sample_data, study_states
from paper_strategy import advance, book_stats, date_ranks, factor_inputs


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    inputs = factor_inputs(adjusted, market)
    dates = market.loc[sample[-4:]].index
    states = study_states(str(dates[0].date()), 'frequency_research', dict.fromkeys(LABELS))

    @cache
    def signal(day):
        return date_ranks(inputs, day, previous_month_signal(day, market.index))

    for i, day in enumerate(dates):
        following = dates[i + 1].date() if i + 1 < len(dates) else None
        points = checkpoints(day.date(), following)
        ranks, preceding = (None, None)
        if points:
            ranks = signal(day)
            if 'weekly_guarded' in points and 'monthly' not in points:
                prior = prior_week(day, market.index)
                if prior is not None:
                    preceding = signal(prior)[0]
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        for state in states.values():
            scheduled = {}
            if ranks is not None:
                scheduled = {mode: ranks for mode, account in state['books'].items()
                             if cadence_due(mode, day, following, account, ranks[0], preceding, market.index)}
            advance(state, str(day.date()), raws, adjs, scheduled_ranks=scheduled)
    return [measure(sample, slip, name, state) for slip, state in states.items() for name in LABELS]


def measure(sample, slip, name, state):
    daily = [row['books'][name] for row in state['history']]
    orders = [order for order in state['orders'] if order['book'] == name]
    stats = book_stats(daily, orders)
    return {'sample': sample, 'stage': 'review' if sample.endswith('2026') else 'selection',
            'slippage': slip, 'strategy': name, 'net': stats['return'], 'drawdown': stats['drawdown'],
            'turnover': stats['turnover'], 'cash': stats['mean_cash'], 'fees': stats['fees'],
            'rebalance_batches': len({order['signal'] for order in orders}), 'fills': stats['fills'],
            'last': state['last']}


def identify(rows):
    table = pd.DataFrame(rows)
    relative = table.pivot(index=['stage', 'sample', 'slippage'], columns='strategy', values='net')
    relative = relative.sub(relative.monthly, axis=0)
    base = relative.xs('selection', level='stage').xs(20, level='slippage')
    candidates = {'alternate_a': ('alternate_a', 'alternate_b'), 'weekly': ('weekly',), 'weekly_guarded': ('weekly_guarded',)}
    development = {name: float(base[list(variants)].median().min()) for name, variants in candidates.items()}
    leader = max(development, key=development.get)
    review = relative.xs('review', level='stage')[list(candidates[leader])]
    return {'selection': leader, 'selection_excess_at_20bp': development,
            'passed': development[leader] > 0 and bool(review.gt(0).all().all()),
            'review_excess': review.reset_index().to_dict(orient='records')}


def main():
    rows = []
    for sample in SAMPLES:
        observations = replay(sample)
        print(pd.DataFrame(observations)[['sample', 'slippage', 'strategy', 'net', 'drawdown', 'turnover',
                                          'rebalance_batches']].to_string(index=False), flush=True)
        rows.extend(observations)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / 'frequency_study.csv', index=False)
    decision = identify(rows)
    write_paper_json(OUTPUT / 'frequency_study.json', {'labels': LABELS, 'metrics': rows, 'decision': decision})
    print(json.dumps(decision, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
