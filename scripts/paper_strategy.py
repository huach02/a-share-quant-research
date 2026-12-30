"""Monthly signals and a long-only virtual exchange. No broker interface."""
from dataclasses import replace
from hashlib import sha256
from math import floor, isclose, isfinite

import pandas as pd

from additional_factors import make_additional_features
from paper_data import month_end_sessions, previous_month_signal, session_quotes
from paper_frequency import FORWARD_FREQUENCY, LABELS as FREQUENCY_LABELS
from portfolio import blend_weights, select_weights
from research_panel import factor_scores, make_features
from trading_costs import TradingCosts


CAPITAL = 100_000
EXPOSURE = .95
NAME_COUNT = 10
RETAIN_RANK = 15
MIN_SIGNAL_NAMES = 35
VOLUME_FACTOR = 'volume_pressure'
CORE_FACTORS = ['momentum_12_1', 'momentum_6_1', 'reversal_1m', 'low_idio_vol']
BOOKS = {'candidate': '等权量价', 'downside': '下行波动配权', 'control': '换股数匹配对照'}
SIGNAL_BOOKS = {'resilience': '下跌日抗压', 'repair': '急跌后修复', 'contracts': '订单兑现'}
EXECUTION_BOOKS = {'near_lot': '整手补仓对照'}
FORWARD_BOOKS = {**BOOKS, **SIGNAL_BOOKS, **EXECUTION_BOOKS,
                 **{key: FREQUENCY_LABELS[mode] + '对照' for key, mode in FORWARD_FREQUENCY.items()}}
FEES = TradingCosts(2.5, 5, 10)
RETRYABLE = {'缺少当日可交易行情', '开盘越过价格保护线'}


def new_account(execution=None):
    return {'cash': CAPITAL, 'units': {}, 'marks': {}, 'pending': [], 'targets': {}, 'execution': execution}


def initial_state(day, mode, *, books=None):
    if books is None:
        names = FORWARD_BOOKS if mode == 'forward' else BOOKS
        books = {key: new_account(key if key in EXECUTION_BOOKS else None) for key in names}
    return {'mode': mode, 'start': day, 'last': None, 'books': books, 'history': [], 'orders': [],
            'last_signal': None, 'preview': {}, 'skipped': []}


def factor_inputs(bars, market):
    features = make_features(bars, market)
    extra = make_additional_features(bars, market)
    closes = pd.DataFrame({code: values.close.where(values.volume.gt(0)) for code, values in bars.items()})
    down = closes.pct_change(fill_method=None).clip(upper=0).pow(2).rolling(63, min_periods=50).mean().pow(.5)
    median = down.median(axis=1)
    return features, extra, 1 / down.clip(lower=.5 * median, upper=2 * median, axis=0)


def factor_ranks(inputs, day, *, minimum=MIN_SIGNAL_NAMES):
    features, extra, _risk = inputs
    factors = pd.DataFrame({code: feature.loc[day, CORE_FACTORS] for code, feature in features.items()}).T
    factors[VOLUME_FACTOR] = pd.Series({code: feature.at[day, VOLUME_FACTOR] for code, feature in extra.items()})
    factors = factors.replace([float('inf'), float('-inf')], float('nan')).dropna()
    if len(factors) < minimum:
        raise ValueError(f'Only {len(factors)} securities have complete usable factors on {day.date()}')
    return factors.rank(pct=True).sub(.5)


def combined(ranks):
    return (2 * factor_scores(ranks) + ranks[VOLUME_FACTOR]) / 3


def date_ranks(inputs, day, previous_day):
    current = combined(factor_ranks(inputs, day))
    prior = combined(factor_ranks(inputs, previous_day)).reindex(current.index).fillna(current)
    scores = (2 * current + prior) / 3
    return scores, inputs[2].loc[day]


def monthly_sessions(raw, adjusted, calendar, days, inputs):
    closes = month_end_sessions(days)
    for day in days:
        ranks = date_ranks(inputs, day, previous_month_signal(day, calendar)) if day in closes else None
        yield day, session_quotes(raw, day), session_quotes(adjusted, day), ranks


def targets_for(book, account, scores, risk, selected=None, *, exposure=EXPOSURE):
    weights = selected if selected is not None else select_weights(scores, account['units'], NAME_COUNT, RETAIN_RANK)
    if book == 'downside':
        weights = blend_weights(weights, risk)
    return (weights * exposure).to_dict()


def matched_control(eligible, previous, replacements, day, *, seed='paper-control-v1'):
    def shuffle_key(code):
        return sha256(f'{seed}/{day}/{code}'.encode()).digest()

    incumbents = set(previous)
    retained = sorted(incumbents.intersection(eligible), key=shuffle_key)[:NAME_COUNT - replacements]
    entrants = sorted(set(eligible).difference(incumbents), key=shuffle_key)[:NAME_COUNT - len(retained)]
    if len(retained) + len(entrants) != NAME_COUNT:
        raise ValueError('Too few eligible stocks for the target-count control')
    return {code: EXPOSURE / NAME_COUNT for code in retained + entrants}


def account_value(account):
    return account['cash'] + sum(units * account['marks'][code] for code, units in account['units'].items())


def book_stats(daily, orders):
    values = pd.Series([CAPITAL, *(row['nav'] for row in daily)])
    days = max(1, len(daily))
    return {'return': float(values.iloc[-1] / CAPITAL - 1),
            'drawdown': float((values / values.cummax() - 1).min()),
            'mean_cash': sum(row['cash'] / row['nav'] for row in daily) / days,
            'turnover': sum(row.get('turnover', 0.) for row in daily) * 252 / days,
            'fees': sum(row['fee'] for row in orders),
            'fills': sum(row['filled'] > 0 for row in orders), 'attempts': len(orders)}


def plan(account, day, target, raw, adjusted, audit=None):
    nav = account_value(account)
    threshold = .005 * nav
    orders = []
    for code in sorted(account['units'].keys() | target.keys()):
        wanted = nav * target.get(code, 0.)
        units = account['units'].get(code, 0.)
        if code not in raw or code not in adjusted:
            difference = wanted - units * account['marks'].get(code, 0.)
            if audit is not None and difference > 0:
                audit.append({'signal': day, 'code': code, 'wanted': difference, 'queued': 0., 'reason': '缺少信号日行情'})
            continue
        raw_close, adj_close = raw[code][1], adjusted[code][1]
        holding = units * adj_close
        difference = wanted - holding
        side = 'buy' if difference > 0 else 'sell'
        close_all = side == 'sell' and code not in target
        material = abs(difference) >= threshold or (units and close_all)
        shares = floor((abs(difference) / raw_close + 1e-8) / 100) * 100 if material else 0
        if material and side == 'buy' and account.get('execution') == 'near_lot':
            extra = (shares + 100) * raw_close - difference
            if extra <= threshold and abs(extra) < difference - shares * raw_close:
                shares += 100
        if side == 'buy' and audit is not None:
            status = '已排队' if shares else '不足一手' if material else '低于最小调仓额'
            audit.append({'signal': day, 'code': code, 'wanted': difference, 'queued': shares * raw_close, 'reason': status})
        if shares or close_all:
            orders.append({'signal': day, 'code': code, 'side': side, 'shares': shares, 'all': close_all,
                           'wait': 1 if side == 'sell' else 2, 'ref': raw_close})
    return sorted(orders, key=lambda order: (order['wait'], -order['shares'] * order['ref'], order['code']))


def fill(account, order, day, raw, adjusted):
    code, side = order['code'], order['side']
    result = {**order, 'date': day, 'filled': 0, 'fee': 0., 'notional': 0., 'price': None}
    if code not in raw or code not in adjusted:
        return {**result, 'status': '缺少当日可交易行情'}
    raw_open, adj_open = raw[code][0], adjusted[code][0]
    if (side == 'buy' and raw_open > order['ref'] * 1.035) or (side == 'sell' and raw_open < order['ref'] * .965):
        return {**result, 'status': '开盘越过价格保护线'}
    units = account['units'].get(code, 0.)
    per_share = raw_open / adj_open
    selling = side == 'sell'
    session = pd.Timestamp(day)
    slip = account.get('slippage_bps', FEES.slippage_bps)
    costs = FEES if slip == FEES.slippage_bps else replace(FEES, slippage_bps=slip)

    def fees(quantity):
        return float(costs.fees(quantity * raw_open, session, selling=selling))
    if selling:
        shares = units / per_share if order['all'] else min(order['shares'], floor(units / per_share / 100 + 1e-8) * 100)
    else:
        lots = floor(account['cash'] / (100 * raw_open))
        shares = min(order['shares'], lots * 100)
        while shares and shares * raw_open + fees(shares) > account['cash'] + 1e-8:
            shares -= 100
    if shares <= 1e-8:
        return {**result, 'status': '可用虚拟现金或份额不足'}
    signed = -1 if selling else 1
    notional, fee = shares * raw_open, fees(shares)
    account['cash'] -= signed * notional + fee
    remaining = units + signed * shares * per_share
    if remaining <= 1e-8:
        account['units'].pop(code, None)
        account['marks'].pop(code, None)
    else:
        account['units'][code] = remaining
    return {**result, 'filled': shares, 'fee': fee, 'notional': notional, 'price': raw_open,
            'status': '部分成交' if not order['all'] and shares < order['shares'] else '模拟成交'}


def advance(state, day, raw, adjusted, ranks=None, *, exposure=EXPOSURE, selected=None, signal_ranks=None,
            scheduled_ranks=None, target_books=None):
    if state['last'] and day <= state['last']:
        return
    row = {'date': day, 'books': {}}
    for key, account in state['books'].items():
        marks = account['marks']
        prior_nav = account_value(account)
        overnight = sum(units * (adjusted[code][0] - marks[code]) for code, units in account['units'].items()
                        if code in adjusted)
        pending = []
        traded, fees = 0., 0.
        execution = account.get('execution')
        for order in account['pending']:
            order['wait'] -= 1
            if order['wait']:
                pending.append(order)
                continue
            result = fill(account, order, day, raw, adjusted)
            traded += result['notional']
            fees += result['fee']
            retry_buy = execution == 'retry_buy' and order['side'] == 'buy'
            retry_exit = execution == 'retry_exit' and order['side'] == 'sell' and order['all']
            if (retry_buy or retry_exit) and not order.get('retried') and result['status'] in RETRYABLE:
                pending.append({**order, 'wait': 1, 'retried': True})
                result['retry_scheduled'] = True
            state['orders'].append({'book': key, **result})
        account['pending'] = pending
        stale = 0
        intraday = 0.
        for code, units in account['units'].items():
            if code not in adjusted:
                stale += 1
                continue
            opening, close = adjusted[code]
            intraday += units * (close - opening)
            marks[code] = close
        nav = account_value(account)
        if account['cash'] < -1e-7 or not isfinite(nav) or nav <= 0:
            raise ValueError('Invalid virtual account balance')
        if not isclose(nav, prior_nav + overnight + intraday - fees, rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError(f'Unreconciled paper P&L for {key} on {day}')
        row['books'][key] = {'nav': nav, 'cash': account['cash'], 'positions': len(account['units']), 'stale': stale,
                             'turnover': traded / nav,
                             'pnl': {'overnight': overnight, 'intraday': intraday, 'fees': fees}}
    if ranks is not None:
        record_targets(state, day, raw, adjusted, ranks, exposure, selected, signal_ranks, target_books)
    for key, (scores, risk) in (scheduled_ranks or {}).items():
        target = targets_for(key, state['books'][key], scores, risk, exposure=exposure)
        queue_targets(state, key, day, target, raw, adjusted)
    state['history'].append(row)
    state['last'] = day


def record_targets(state, day, raw, adjusted, ranks, exposure=EXPOSURE, selected=None, signal_ranks=None, target_books=None):
    scores, risk = ranks
    candidate = state['books']['candidate']
    if selected is None:
        selected = select_weights(scores, candidate['units'], NAME_COUNT, RETAIN_RANK)
    replacements = len(set(selected.index).difference(candidate['targets']))
    for key, account in state['books'].items():
        if key in FORWARD_FREQUENCY or target_books is not None and key not in target_books:
            continue
        if key == 'control':
            target = matched_control(scores.index, account['targets'], replacements, day)
        elif key in SIGNAL_BOOKS:
            if not signal_ranks or key not in signal_ranks:
                continue
            ranking = signal_ranks[key]
            target = targets_for(key, account, ranking, risk, exposure=exposure)
        else:
            target = targets_for(key, account, scores, risk, selected, exposure=exposure)
        queue_targets(state, key, day, target, raw, adjusted)
    state['last_signal'] = day


def queue_targets(state, key, day, target, raw, adjusted):
    account = state['books'][key]
    account['targets'] = target
    account['last_signal'] = day
    audit = []
    account['pending'].extend(plan(account, day, target, raw, adjusted, audit))
    state.setdefault('intents', []).extend({'book': key, **entry} for entry in audit)
