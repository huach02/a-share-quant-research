"""Measure execution changes with frozen monthly stock targets and opening limits."""
import pandas as pd

from paper_data import PAPER_OUTPUT as OUTPUT, month_end_sessions, previous_month_signal, session_quotes, write_paper_json
from paper_research import study_states
from paper_strategy import RETRYABLE, advance, book_stats, date_ranks, factor_inputs
from run_forward_research import CASES, read_sample


MODES = {'candidate': '原执行', 'near_lot': '目标约束补一手', 'retry_buy': '买单次日有限重试'}


def book_intents(state, key):
    intents = {(row['signal'], row['code']): dict(row) for row in state.get('intents', []) if row['book'] == key}
    for row in state['orders']:
        if row['book'] != key or row['side'] != 'buy':
            continue
        intent = intents[row['signal'], row['code']]
        intent['filled_value'] = intent.get('filled_value', 0.) + row['filled'] * row['ref']
        intent['last_status'] = row['status']
        intent['attempts'] = intent.get('attempts', 0) + 1
    return list(intents.values())


def summarize_book(state, key, sample, slip):
    daily = [row['books'][key] for row in state['history']]
    orders = [order for order in state['orders'] if order['book'] == key]
    stats = book_stats(daily, orders)
    intents = book_intents(state, key)
    wanted = sum(item['wanted'] for item in intents)
    queued = sum(item['queued'] for item in intents)
    filled = sum(min(item['queued'], item.get('filled_value', 0.)) for item in intents)
    filled_intent = sum(min(item['wanted'], item.get('filled_value', 0.)) for item in intents)
    buckets = {'sublot': 0., 'below_band': 0., 'no_signal_quote': 0., 'rounded': 0., 'guard': 0., 'other_fill': 0.}
    for item in intents:
        not_queued = max(item['wanted'] - item['queued'], 0.)
        not_filled = max(item['queued'] - item.get('filled_value', 0.), 0.)
        reason = {'不足一手': 'sublot', '低于最小调仓额': 'below_band', '缺少信号日行情': 'no_signal_quote'}.get(item['reason'], 'rounded')
        buckets[reason] += not_queued
        bucket = 'guard' if item.get('last_status') in RETRYABLE else 'other_fill'
        buckets[bucket] += not_filled
    return {'sample': sample, 'slippage': slip, 'strategy': key, 'return': stats['return'],
            'drawdown': stats['drawdown'], 'cash': stats['mean_cash'],
            'fees': stats['fees'], 'want_yuan': wanted,
            'buy_fill': filled / queued if queued else 0.,
            'buy_intent_fill': filled_intent / wanted if wanted else 0.,
            'successful_retries': sum(order.get('retried', False) and order['filled'] > 0 for order in orders), **buckets}


def replay(sample):
    raw, adjusted, market, _ = read_sample(sample)
    dates = market.loc[sample[-4:]].index
    inputs = factor_inputs(adjusted, market)
    states = study_states(str(dates[0].date()), 'execution_research', {name: name for name in MODES})
    month_ends = month_end_sessions(dates)
    for day in dates:
        ranks = date_ranks(inputs, day, previous_month_signal(day, market.index)) if day in month_ends else None
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        for state in states.values():
            advance(state, str(day.date()), raws, adjs, ranks)
    return [summarize_book(state, key, sample, slip) for slip, state in states.items() for key in MODES]


def main():
    rows = []
    for sample in CASES:
        metrics = replay(sample)
        print(pd.DataFrame(metrics)[['sample', 'slippage', 'strategy', 'return', 'drawdown', 'cash', 'buy_fill',
                                     'buy_intent_fill', 'fees', 'successful_retries']].to_string(index=False), flush=True)
        rows.extend(metrics)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT / 'execution_upgrade.csv', index=False)
    write_paper_json(OUTPUT / 'execution_upgrade.json', {'labels': MODES, 'metrics': rows})


if __name__ == '__main__':
    main()
