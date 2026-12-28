"""Compare practical rebalance frequencies with the current paper exchange."""
from functools import lru_cache
from hashlib import sha256
import json

import pandas as pd

from download_intraday_cohort import CACHE as MINUTES
from download_panel import CONFIG, ROOT
from paper_data import previous_month_signal, session_quotes
from paper_frequency import LABELS, cadence_due, checkpoints, prior_week
from paper_strategy import CAPITAL, advance, date_ranks, factor_inputs, initial_state, new_account
from research_panel import load_bars
from run_factor_forward_check import extend_quotes
from run_forward_research import CASES, read_sample


OUTPUT = ROOT / 'reports/local/paper'
SAMPLES = [*CASES, 'large_2026']
SLIPPAGES = (10, 20)


def raw_from_minutes(adjusted):
    snapshot = MINUTES / 'snapshot_2026_2026.json'
    hashes = json.loads(snapshot.read_text(encoding='utf-8'))['sha256']
    raw = {}
    for name, expected in hashes.items():
        code = name.removeprefix('2026_').removesuffix('.csv.gz')
        if code not in adjusted:
            continue
        path = MINUTES / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Minute archive checksum failed for {name}')
        frame = pd.read_csv(path, parse_dates=['timestamp'])
        if frame.timestamp.duplicated().any() or not frame.timestamp.is_monotonic_increasing:
            raise ValueError(f'Unexpected minute chronology for {name}')
        session = frame.timestamp.dt.normalize()
        grouped = frame.groupby(session)
        daily = grouped.agg(open=('open', 'first'), close=('close', 'last'), volume=('volume', 'sum'))
        first = grouped.timestamp.first().dt.strftime('%H:%M')
        last = grouped.timestamp.last().dt.strftime('%H:%M')
        raw[code] = daily.loc[first.eq('09:35') & last.eq('15:00')].reindex(adjusted[code].index)
    if len(raw) < 45:
        raise ValueError('Large-cap review has an incomplete minute cohort')
    active = pd.DataFrame({code: frame.open.notna() & frame.volume.gt(0) for code, frame in adjusted.items()})
    known = pd.DataFrame({code: frame.open.notna() & frame.close.notna() & frame.volume.gt(0) for code, frame in raw.items()})
    rate = (known.reindex(columns=active.columns, fill_value=False) & active).sum(axis=1) / active.sum(axis=1)
    if rate.loc['2026'].lt(.90).any():
        raise ValueError('Large-cap review has an incomplete opening/closing quote session')
    return raw


def sample_data(sample):
    if sample != 'large_2026':
        raw, adjusted, market, _ = read_sample(sample)
        return raw, adjusted, market
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    adjusted, market = extend_quotes(load_bars(config)[0], config['conversion']['from'])
    return raw_from_minutes(adjusted), adjusted, market


def replay(sample):
    raw, adjusted, market = sample_data(sample)
    inputs = factor_inputs(adjusted, market)
    dates = market.index[market.index.year == int(sample[-4:])]
    states = {}
    for slip in SLIPPAGES:
        state = initial_state(str(dates[0].date()), 'frequency_research')
        state['books'] = {key: {**new_account(), 'slippage_bps': slip} for key in LABELS}
        states[slip] = state

    @lru_cache(maxsize=None)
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
    daily = pd.DataFrame([row['books'][name] for row in state['history']])
    equity = pd.Series([CAPITAL, *daily.nav])
    orders = [order for order in state['orders'] if order['book'] == name]
    rebalances = {order['signal'] for order in orders}
    return {'sample': sample, 'stage': 'review' if sample.endswith('2026') else 'selection',
            'slippage': slip, 'strategy': name, 'net': float(equity.iloc[-1] / CAPITAL - 1),
            'drawdown': float((equity / equity.cummax() - 1).min()), 'turnover': float(daily.turnover.mean() * 252),
            'cash': float((daily.cash / daily.nav).mean()), 'fees': sum(order['fee'] for order in orders),
            'rebalance_batches': len(rebalances), 'fills': sum(order['filled'] > 0 for order in orders),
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
    destination = OUTPUT / 'frequency_study.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps({'labels': LABELS, 'metrics': rows, 'decision': decision},
                                    ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(destination)
    print(json.dumps(decision, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
