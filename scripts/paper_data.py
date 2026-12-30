"""Use verified local archives for replay and Tencent daily bars for the forward book."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from download_fundamental_inputs import HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION, MID_CACHE, MID_CODES, codes
from download_lot_quotes import CACHE
from download_panel import ROOT, fetch
from run_factor_forward_check import read_quotes
from run_fundamental_transfer import midcap_bars


CHINA = timezone(timedelta(hours=8), 'Asia/Shanghai')
PAPER_OUTPUT = ROOT / 'reports/local/paper'
SSE_2027 = [('01-01', '01-03'), ('02-05', '02-13'), ('04-03', '04-05'), ('05-01', '05-05'),
            ('06-09', '06-09'), ('09-15', '09-15'), ('10-01', '10-07')]
COLUMNS = ['date', 'open', 'close', 'high', 'low', 'volume']
SAMPLES = {'third_2025': (HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION),
           'mid_2025': (MID_CACHE, MID_CODES, None), 'mid_2026': (MID_CACHE, MID_CODES, None)}
MEMBERS = tuple(code for code in codes(HOLDOUT_CODES) if code != HOLDOUT_CONVERSION['from']) + (HOLDOUT_CONVERSION['to'],)


def planned_session(day):
    if day.weekday() >= 5:
        return False
    if day.year != 2027:
        return day.year == 2026 and day.month == 12
    return not any(left <= day.strftime('%m-%d') <= right for left, right in SSE_2027)


def next_session(day):
    next_day = day + timedelta(days=1)
    while next_day <= date(2027, 12, 31):
        if planned_session(next_day):
            return next_day
        next_day += timedelta(days=1)
    return None


def verified_sessions(calendar, today, previous):
    """Return only the unbooked sessions after matching the exchange calendar."""
    first = date.fromisoformat(previous) if previous else today
    expected = pd.DatetimeIndex([day for day in pd.date_range(first, today) if planned_session(day.date())])
    observed = calendar[(calendar >= pd.Timestamp(first)) & (calendar <= pd.Timestamp(today))]
    if observed.tolist() != expected.tolist():
        missing = ', '.join(str(day.date()) for day in expected.difference(observed))
        unexpected = ', '.join(str(day.date()) for day in observed.difference(expected))
        details = '；'.join(part for part in [f'缺少 {missing}' if missing else '',
                                             f'额外 {unexpected}' if unexpected else ''] if part)
        raise ValueError(f'指数日线与交易日历不符（{details or "日期重复或顺序异常"}）')
    return observed[1:] if previous else observed


def symbol(code):
    return ('sh' if code.startswith('6') else 'sz') + code


def online_series(ticker, first, last, mode=''):
    key = 'hfqday' if mode else 'day'
    payload = fetch(ticker, first, last, mode)
    rows = payload.get(key, [])
    if not rows and payload:
        raise ValueError(f'{ticker} did not return {key}')
    frame = pd.DataFrame([row[:6] for row in rows], columns=COLUMNS)
    frame['date'] = pd.to_datetime(frame['date'], format='%Y-%m-%d')
    frame = frame.set_index('date').sort_index().loc[str(first):str(last)]
    frame = frame.apply(pd.to_numeric, errors='raise')
    if (not frame.index.is_unique or not np.isfinite(frame).all().all() or
            frame[['open', 'close', 'high', 'low']].le(0).any().any() or frame['volume'].lt(0).any()):
        raise ValueError(f'Invalid daily series for {ticker}')
    return frame


def online_quotes(first, last, market, universe, anchors, *, raw_required=None):
    def get(code):
        ticker = symbol(code)
        raw = None
        if raw_required is None or code in raw_required:
            raw = online_series(ticker, first, last).reindex(market.index)
        adjusted = online_series(ticker, first, last, 'hfq').reindex(market.index)
        if code in anchors:
            stamp, value = anchors[code]
            overlapping = adjusted.close.get(pd.Timestamp(stamp))
            if overlapping is None or not np.isfinite(overlapping) or overlapping <= 0:
                raise ValueError(f'Cannot check the adjusted-price anchor for {code} on {stamp}')
            adjusted[['open', 'close', 'high', 'low']] *= value / overlapping
        return code, raw, adjusted

    with ThreadPoolExecutor(max_workers=3) as jobs:
        observed = list(jobs.map(get, sorted(universe)))
    return {code: quotes for code, quotes, _ in observed if quotes is not None}, {code: quotes for code, _, quotes in observed}


def replay_quotes(sample):
    source, cohort, conversion = SAMPLES[sample]
    adjusted, market = midcap_bars(source, cohort, conversion)
    retired = conversion['from'] if conversion else None
    return archived_raw(sample, adjusted, retired), adjusted, market


def archived_raw(sample, adjusted, retired=None):
    folder = CACHE / sample
    manifest = json.loads((folder / 'snapshot.json').read_text(encoding='utf-8'))
    raw = {}
    for code in adjusted:
        name = f'{symbol(code)}_raw.csv'
        if name not in manifest:
            if code == retired:
                continue
            raise ValueError(f'Missing archive entry for {name}')
        path = folder / name
        if sha256(path.read_bytes()).hexdigest() != manifest[name]:
            raise ValueError(f'Invalid raw daily checksum for {name}')
        raw[code] = read_quotes(path).reindex(adjusted[code].index)
    return raw


def session_quotes(series, day):
    prices = {}
    for code, frame in series.items():
        quote = tuple(frame.at[day, column] for column in ('open', 'close', 'volume'))
        if all(pd.notna(value) and value > 0 for value in quote):
            opening, close, _ = quote
            prices[code] = (float(opening), float(close))
    return prices


def month_end_sessions(calendar):
    """Use a following archived session to confirm the month has ended."""
    return set(calendar[:-1][calendar[:-1].month != calendar[1:].month])


def write_paper_json(path, value, *, indent=None):
    temporary = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            json.dump(value, temporary, ensure_ascii=False, allow_nan=False, indent=indent)
            if indent is not None:
                temporary.write('\n')
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def previous_month_signal(day, calendar):
    boundary = day.normalize().replace(day=1)
    position = calendar.searchsorted(boundary)
    if position == 0:
        raise ValueError('Previous monthly closing session is missing')
    return calendar[position - 1]
