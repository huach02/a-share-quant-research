"""Measure execution changes with frozen monthly stock targets and opening limits."""
import json

import pandas as pd

from download_panel import ROOT
from paper_data import previous_month_signal, session_quotes
from paper_strategy import CAPITAL, advance, date_ranks, factor_inputs, initial_state, new_account
from run_forward_research import CASES, read_sample


OUTPUT = ROOT / 'reports/local/paper'
MODES = {'candidate': '原执行', 'near_lot': '目标约束补一手', 'retry_buy': '买单次日有限重试'}
SLIPPAGES = (10, 20)


def book_intents(state, key):
    intents = {(row['signal'], row['code']): dict(row) for row in state.get('intents', []) if row['book'] == key}
    for row in state['orders']:
        if row['book'] != key or row['side'] != 'buy':
            continue
        intent = intents[row['signal'], row['code']]
        intent['filled_value'] = intent.get('filled_value', 0.) + row['filled'] * row['ref']
        intent['last_status'] = row['status']
        intent['attempts'] = intent.get('attempts', 0) + 1
        intent['retried'] = bool(row.get('retried'))
    return list(intents.values())


def summarize_book(state, key, sample, slip):
    daily = pd.DataFrame([{'date': row['date'], **row['books'][key]} for row in state['history']])
    equity = pd.Series([CAPITAL, *daily.nav])
    orders = [order for order in state['orders'] if order['book'] == key]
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
        bucket = 'guard' if item.get('last_status') in {'缺少当日可交易行情', '开盘越过价格保护线'} else 'other_fill'
        buckets[bucket] += not_filled
    return {'sample': sample, 'slippage': slip, 'strategy': key, 'return': float(equity.iloc[-1] / CAPITAL - 1),
            'drawdown': float((equity / equity.cummax() - 1).min()), 'cash': float((daily.cash / daily.nav).mean()),
            'fees': sum(order['fee'] for order in orders), 'want_yuan': wanted,
            'buy_fill': filled / queued if queued else 0.,
            'buy_intent_fill': filled_intent / wanted if wanted else 0.,
            'successful_retries': sum(order.get('retried', False) and order['filled'] > 0 for order in orders), **buckets}


def replay(sample):
    raw, adjusted, market, _ = read_sample(sample)
    dates = market.index[market.index.year == int(sample[-4:])]
    inputs = factor_inputs(adjusted, market)
    states = {}
    for slip in SLIPPAGES:
        state = initial_state(str(dates[0].date()), 'execution_research')
        state['books'] = {key: {**new_account(), 'slippage_bps': slip, 'execution': key} for key in MODES}
        states[slip] = state
    for i, day in enumerate(dates):
        month_end = i + 1 < len(dates) and dates[i + 1].month != day.month
        ranks = date_ranks(inputs, day, previous_month_signal(day, market.index)) if month_end else None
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
    csv_path = OUTPUT / 'execution_upgrade.csv'
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    destination = OUTPUT / 'execution_upgrade.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps({'labels': MODES, 'metrics': rows}, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(destination)


if __name__ == '__main__':
    main()
