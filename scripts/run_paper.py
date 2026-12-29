"""Run archived replays or operate the local forward paper-trading dashboard."""
from argparse import ArgumentParser
from contextlib import closing
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
import sqlite3
from threading import Event, Thread

import pandas as pd

from download_panel import ROOT
from paper_construction import forward_attribution
from paper_data import (CHINA, MEMBERS, SAMPLES, next_session, online_quotes, online_series, planned_session,
                        previous_month_signal, replay_quotes, session_quotes, verified_sessions)
from paper_frequency import FORWARD_FREQUENCY, LABELS as FREQUENCY_LABELS, cadence_due, checkpoints, prior_week
from paper_signals import OVERLAY_COVERAGE, close_matrix, contract_intensity, market_state, overlay, shock_factors
from paper_strategy import (CAPITAL, EXECUTION_BOOKS, FORWARD_BOOKS, SIGNAL_BOOKS, VOLUME_FACTOR, advance, date_ranks,
                            factor_inputs, factor_ranks, initial_state, new_account, targets_for)


OUTPUT = ROOT / 'reports/local/paper'
PAGE = ROOT / 'scripts/paper_dashboard.html'
STUDY_SNAPSHOT = ROOT / 'reports/paper_study_snapshot.json'
STUDIES = {'execution': 'execution_upgrade.json', 'frequency': 'frequency_study.json',
           'construction': 'construction_study.json', 'strategy_review': 'strategy_review.json'}
LOG = logging.getLogger('paper')


def summary(state):
    result = {}
    for key in state['books']:
        daily = [row['books'][key] for row in state['history'] if key in row['books']]
        values = pd.Series([CAPITAL, *(row['nav'] for row in daily)])
        orders = [row for row in state['orders'] if row['book'] == key]
        result[key] = {'return': float(values.iloc[-1] / CAPITAL - 1),
                       'drawdown': float((values / values.cummax() - 1).min()),
                       'mean_cash': sum(row['cash'] / row['nav'] for row in daily) / max(1, len(daily)),
                       'turnover': sum(row.get('turnover', 0.) for row in daily) * 252 / max(1, len(daily)),
                       'fees': sum(row['fee'] for row in orders),
                       'fills': sum(row['filled'] > 0 for row in orders), 'attempts': len(orders)}
        audited = [(row['date'], row['books'][key]['pnl']) for row in state['history']
                   if key in row['books'] and 'pnl' in row['books'][key]]
        if audited:
            result[key]['pnl'] = {'from': audited[0][0], 'through': audited[-1][0], 'days': len(audited),
                                  **{part: sum(entry[part] for _, entry in audited)
                                     for part in ('overnight', 'intraday', 'fees')}}
    return result


def replay(sample):
    raw, adjusted, market = replay_quotes(sample)
    dates = market.index[market.index.year == int(sample[-4:])]
    state = initial_state(str(dates[0].date()), 'replay')
    state['books'].update({key: new_account() for key in SIGNAL_BOOKS if key != 'contracts'})
    inputs = factor_inputs(adjusted, market)
    factors = shock_factors(close_matrix(adjusted), market)
    signals = {}
    for position, day in enumerate(dates):
        # The last observation cannot establish the next session from the archive alone.
        month_end = position + 1 < len(dates) and dates[position + 1].month != day.month
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        ranks = date_ranks(inputs, day, previous_month_signal(day, market.index)) if month_end else None
        variations = None
        if ranks is not None:
            signals[day] = ranks[0]
            variations, _ = price_signal_ranks(ranks[0], factors, day)
        advance(state, str(day.date()), raws, adjs, ranks, signal_ranks=variations)
    state.update({'source': '本地历史归档', 'sample': sample, 'summary': summary(state),
                  'factors': diagnose_factors(dates, adjusted, inputs, signals)})
    return state


def diagnose_factors(dates, adjusted, inputs, signals):
    opening = pd.DataFrame({code: series.open.where(series.volume.gt(0)) for code, series in adjusted.items()})
    diagnostics = {key: [] for key in ['综合量价', '中期趋势', '月度反转', '特异低波', '量价压力']}
    for day, following in zip(signals, list(signals)[1:]):
        start, end = (dates.get_loc(stamp) + 2 for stamp in (day, following))
        if end >= len(dates):
            continue
        forward_return = opening.loc[dates[end]] / opening.loc[dates[start]] - 1
        ranks = factor_ranks(inputs, day)
        columns = [signals[day], ranks[['momentum_12_1', 'momentum_6_1']].mean(axis=1),
                   ranks.reversal_1m, ranks.low_idio_vol, ranks[VOLUME_FACTOR]]
        for key, scores in zip(diagnostics, columns, strict=True):
            paired = pd.DataFrame({'score': scores, 'return': forward_return}).dropna().sort_values('score')
            count = len(paired) // 5
            if count < 5 or paired.score.nunique() < 2:
                continue
            ic = paired.score.corr(paired['return'], method='spearman')
            if pd.notna(ic):
                spread = paired['return'].iloc[-count:].mean() - paired['return'].iloc[:count].mean()
                diagnostics[key].append((ic, spread))
    result = []
    for key, observations in diagnostics.items():
        if observations:
            values = pd.DataFrame(observations, columns=['ic', 'spread'])
            result.append({'name': key, 'months': len(values), 'ic': float(values.ic.mean()),
                           'positive': int(values.ic.gt(0).sum()), 'spread': float(values.spread.mean())})
    return result


def replay_all():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for sample in SAMPLES:
        state = replay(sample)
        target = OUTPUT / f'{sample}.json'
        with open(temporary := target.with_suffix('.tmp'), 'w', encoding='utf-8') as stream:
            json.dump(state, stream, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, target)
        for book, stats in state['summary'].items():
            print(f"{sample} {book}: return={stats['return']:+.2%} drawdown={stats['drawdown']:.2%} "
                  f"turnover={stats['turnover']:.2f} cash={stats['mean_cash']:.2%} "
                  f"fills={stats['fills']}/{stats['attempts']} fees={stats['fees']:.2f}", flush=True)


def database():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUTPUT / 'forward.sqlite', timeout=8)
    db.execute('CREATE TABLE IF NOT EXISTS account (id INTEGER PRIMARY KEY CHECK (id = 1), state TEXT NOT NULL)')
    db.commit()
    return db


def load(db):
    row = db.execute('SELECT state FROM account WHERE id = 1').fetchone()
    return json.loads(row[0]) if row else None


def persist(db, state, previous):
    db.execute('BEGIN IMMEDIATE')
    current = load(db)
    if (current['last'] if current else None) != previous:
        db.rollback()
        raise RuntimeError('Another forward update completed first. Reload before retrying.')
    db.execute('INSERT OR REPLACE INTO account VALUES (1, ?)', (json.dumps(state, ensure_ascii=False, allow_nan=False),))
    db.commit()


def adapt_forward_state():
    with closing(database()) as db:
        db.execute('BEGIN IMMEDIATE')
        state = load(db)
        if not state or all(key in state['books'] for key in FORWARD_BOOKS):
            return state
        for key in FORWARD_BOOKS:
            if key not in state['books']:
                state['books'][key] = new_account(key if key in EXECUTION_BOOKS else None)
                if state['history']:
                    state['history'][-1]['books'][key] = {'nav': CAPITAL, 'cash': CAPITAL, 'positions': 0,
                                                         'stale': 0, 'turnover': 0.}
        db.execute('UPDATE account SET state = ? WHERE id = 1', (json.dumps(state, ensure_ascii=False, allow_nan=False),))
        db.commit()
        return state


def market_observation(adjusted, volume, day):
    closes = close_matrix(adjusted)
    reading = market_state(closes, volume).loc[day]
    if reading.isna().any() or closes.loc[day].count() < .90 * len(MEMBERS):
        raise ValueError('市场宽度或成交量历史不足')
    return {'date': str(day.date()), 'source': '腾讯证券', 'breadth': float(reading.breadth),
            'breadth_5': float(reading.breadth_5), 'volume_ratio': float(reading.volume_ratio), 'weak': bool(reading.weak)}


def archived_observation():
    path = ROOT / 'reports/local/forward_research/market.json'
    if not path.is_file():
        return None
    archive = json.loads(path.read_text(encoding='utf-8'))
    return {'date': archive['asof'], 'source': archive['source'], 'breadth': archive['cohort_breadth_above_20d'],
            'breadth_5': archive['cohort_breadth_5d'], 'volume_ratio': archive['csi500_volume_5d_to_60d'],
            'weak': archive['scenario'] == 'weak'}


def contract_observation(codes, day):
    try:
        values = contract_intensity(codes, day)
    except (OSError, ValueError, TypeError) as exc:
        LOG.warning('Order factor input not ready: %s', exc)
        return pd.Series(dtype=float), {'mode': '披露文件待核对', 'verified': 0, 'eligible': len(codes)}
    sufficient = len(values) >= OVERLAY_COVERAGE * len(codes) and values.nunique() > 1
    return values, {'mode': '启用' if sufficient else '等待可核验披露', 'verified': len(values), 'eligible': len(codes)}


def price_signal_ranks(base, factors, day):
    observations, rankings = {}, {}
    for key, frame in factors.items():
        values = frame.loc[day].reindex(base.index)
        available = int(values.notna().sum())
        observations[key] = {'mode': '启用' if available >= OVERLAY_COVERAGE * len(base) else '覆盖不足，使用原量价',
                             'verified': available, 'eligible': len(base)}
        rankings[key] = overlay(base, values)
    return rankings, observations


def prospective_ranks(base, adjusted, market, day):
    rankings, observations = price_signal_ranks(base, shock_factors(close_matrix(adjusted), market), day)
    values, observations['contracts'] = contract_observation(tuple(base.index), day.date())
    if observations['contracts']['mode'] == '启用':
        rankings['contracts'] = overlay(base, values)
    return rankings, observations


def forward(now, *, prepare_preview=False):
    state = adapt_forward_state()
    today = now.date()
    if now.hour < 18 or not planned_session(today):
        return '等待交易日 18:00 后的收盘数据'
    previous = state['last'] if state else None
    if previous and previous >= str(today):
        return '当日行情与账本已同步'
    following = next_session(today)
    date_points = checkpoints(today, following)
    month_signal = 'monthly' in date_points
    cadence_point = any(mode in date_points for mode in FORWARD_FREQUENCY.values())
    preview_monthly = month_signal or prepare_preview or state is None
    pending_history = preview_monthly or cadence_point
    first = today - timedelta(days=550 if pending_history else 130)
    if previous:
        first = min(first, date.fromisoformat(previous) - timedelta(days=5))
    index_daily = online_series('sh000905', first, today)
    market = index_daily.close.dropna()
    if market.empty or market.index[-1].date() != today:
        raise ValueError('行情源尚未返回今日指数收盘数据')
    if state is None:
        state = initial_state(str(today), 'forward')
        state['started_at'] = now.isoformat(timespec='seconds')
        state['anchors'] = {}
    universe = set(MEMBERS) if pending_history else set()
    for book in state['books'].values():
        universe.update(book['units'])
        universe.update(order['code'] for order in book['pending'])
    if universe and state['anchors']:
        anchor_dates = [date.fromisoformat(state['anchors'][code][0]) for code in universe if code in state['anchors']]
        first = min([first, *anchor_dates])
        if first < market.index[0].date():
            index_daily = online_series('sh000905', first, today)
            market = index_daily.close.dropna()
    dates = verified_sessions(market.index, today, previous)
    raw, adjusted = online_quotes(first, today, market, universe, state['anchors'])
    monitor = dict(adjusted)
    day_today = market.index[-1]
    try:
        if not pending_history:
            missing = set(MEMBERS).difference(monitor)
            _, additional = online_quotes(first, today, market, missing, {}, raw_required=set())
            monitor.update(additional)
        state['market_watch'] = market_observation(monitor, index_daily.volume, day_today)
        state.pop('market_warning', None)
    except (OSError, ValueError, KeyError) as exc:
        LOG.warning('Breadth monitoring postponed: %s', exc)
        state['market_warning'] = '全池行情未齐，显示最近一次可核验数据'
    signals, ranks, scheduled = None, None, {}
    if pending_history:
        inputs = factor_inputs(adjusted, market)
        ranks = date_ranks(inputs, day_today, previous_month_signal(day_today, market.index))
        if cadence_point or month_signal:
            previous_scores = None
            if not month_signal and 'weekly_guarded' in FORWARD_FREQUENCY.values():
                previous_week = prior_week(day_today, market.index)
                if previous_week is not None:
                    previous_scores, _ = date_ranks(inputs, previous_week, previous_month_signal(previous_week, market.index))
            scheduled = {key: ranks for key, mode in FORWARD_FREQUENCY.items()
                         if cadence_due(mode, day_today, following, state['books'][key], ranks[0], previous_scores, market.index)}
    if preview_monthly:
        signals, descriptions = prospective_ranks(ranks[0], adjusted, market, day_today)
        state['research'] = {'date': str(today), 'scores': descriptions}
        state['preview'] = {'date': str(today), 'target': targets_for('candidate', state['books']['candidate'], *ranks)}
        state['preview']['overlays'] = {key: targets_for(key, state['books'][key], scores, ranks[1])
                                        for key, scores in signals.items()}
    benchmark_returns = market.pct_change(fill_method=None)
    for day in dates:
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        if day.date() < today:
            missed = checkpoints(day.date(), next_session(day.date()))
            if 'monthly' in missed or any(mode in missed for mode in FORWARD_FREQUENCY.values()):
                state['skipped'].append(f'{day.date()} 收盘未在线，未补生成调仓指令')
        if pending_history and day.date() == today:
            coverage = len(raws.keys() & adjs.keys()) / len(MEMBERS)
            if coverage < .90:
                raise ValueError(f'双口径当日行情覆盖只有 {coverage:.0%}，暂缓更新')
        ready = ranks if day.date() == today and month_signal else None
        advance(state, str(day.date()), raws, adjs, ready, signal_ranks=signals if ready is not None else None,
                scheduled_ranks=scheduled if day.date() == today else None)
        index_move = benchmark_returns.at[day]
        if state['history'][-1]['date'] == str(day.date()) and pd.notna(index_move):
            state['history'][-1]['benchmark_return'] = float(index_move)
        for code, (_, close) in adjs.items():
            state['anchors'][code] = [str(day.date()), close]
    state['source'] = '腾讯证券收盘日线'
    state['summary'] = summary(state)
    with closing(database()) as db:
        persist(db, state, previous)
    return f'已同步 {today} 收盘行情与模拟账本'


def next_dates(now, mode='monthly', *, start_after=None):
    day = now.date()
    while day.year <= 2027 and (start_after and str(day) <= start_after or
                               not planned_session(day) or mode not in checkpoints(day, next_session(day))):
        day += timedelta(days=1)
    if day.year > 2027:
        return {}
    sale = next_session(day)
    purchase = next_session(sale)
    return {'signal': str(day), 'sell': str(sale), 'buy': str(purchase)}


def study_snapshot():
    return json.loads(STUDY_SNAPSHOT.read_text(encoding='utf-8')) if STUDY_SNAPSHOT.is_file() else {}


def local_studies(fallback):
    result = dict(fallback)
    for key, filename in STUDIES.items():
        source = OUTPUT / filename
        if source.is_file():
            result[key] = json.loads(source.read_text(encoding='utf-8'))
    return result


def export_studies():
    payload = local_studies({})
    if payload.keys() != STUDIES.keys():
        raise ValueError('Run all four paper studies before exporting the summary')
    STUDY_SNAPSHOT.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    print(STUDY_SNAPSHOT.relative_to(ROOT))


def serve(port, *, archive_only=False):
    bundled = study_snapshot()
    existing = None if archive_only else adapt_forward_state()
    message = f"账本已更新至 {existing['last']}，等待下一次收盘" if existing else '等待首次收盘行情同步'
    if archive_only:
        message = '离线历史研究 · 随版本发布的汇总'
    status = {'message': message, 'updated_at': None}
    stop = Event()

    def watcher():
        successful_date = None
        while not stop.is_set():
            now = datetime.now(CHINA)
            if now.date() != successful_date and now.hour >= 18 and planned_session(now.date()):
                status.update(message='正在核对收盘行情', updated_at=now.isoformat(timespec='seconds'))
                try:
                    status.update(message=forward(now), updated_at=datetime.now(CHINA).isoformat(timespec='seconds'))
                    successful_date = now.date()
                except (OSError, ValueError, RuntimeError, KeyError, sqlite3.Error) as exc:
                    LOG.exception('Paper update failed')
                    status.update(message=f'同步暂缓，将自动重试。{exc}', updated_at=now.isoformat(timespec='seconds'))
                    stop.wait(600)
            stop.wait(60)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/':
                self.respond(PAGE.read_bytes(), 'text/html; charset=utf-8')
            elif path == '/api/state':
                if archive_only:
                    data = {**bundled, 'archive_only': True, 'replays': [], 'status': status}
                    self.send_state(data)
                    return
                with closing(database()) as db:
                    state = load(db)
                if state:
                    state['summary'] = summary(state)
                replays = []
                for sample in SAMPLES:
                    source = OUTPUT / f'{sample}.json'
                    if source.is_file():
                        replays.append(json.loads(source.read_text(encoding='utf-8')))
                now = datetime.now(CHINA)
                latest_watch = state.get('market_watch') if state else None
                _, orders_ready = contract_observation(MEMBERS, now.date())
                cadence = {}
                for key, mode in FORWARD_FREQUENCY.items():
                    book = state['books'].get(key, {}) if state else {}
                    last = book.get('last_signal')
                    cadence[key] = {'mode': FREQUENCY_LABELS[mode], 'last_signal': last,
                                    'next': next_dates(now, mode if last else 'monthly', start_after=state['last'] if state else None)}
                data = {**local_studies(bundled), 'forward': state, 'replays': replays, 'status': status, 'calendar': next_dates(now),
                        'labels': FORWARD_BOOKS, 'market': latest_watch or archived_observation(), 'contracts': orders_ready,
                        'cadence': cadence,
                        'forward_attribution': forward_attribution(state['history']) if state else {}}
                self.send_state(data)
            else:
                self.send_error(404)

        def send_state(self, data):
            self.respond(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

        def respond(self, data, kind):
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, _message, *_args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        if not archive_only:
            Thread(target=watcher, name='paper-watch', daemon=True).start()
        print(f'Paper trading dashboard: http://127.0.0.1:{port}', flush=True)
        try:
            server.serve_forever()
        finally:
            stop.set()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['replay', 'sync', 'serve', 'export-studies'])
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--archive-only', action='store_true', help='Serve bundled studies without opening the forward book')
    args = parser.parse_args()
    if args.archive_only and args.command != 'serve':
        parser.error('--archive-only is available only with serve')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.command == 'replay':
        replay_all()
    elif args.command == 'sync':
        print(forward(datetime.now(CHINA), prepare_preview=True))
    elif args.command == 'export-studies':
        export_studies()
    else:
        serve(args.port, archive_only=args.archive_only)


if __name__ == '__main__':
    main()
