"""Exchange-session schedules for fair cadence comparisons."""
from datetime import date, timedelta

import pandas as pd

from portfolio import ordered_scores


ANCHOR = date(2020, 1, 6)
LABELS = {'monthly': '月频', 'alternate_a': '双周 A', 'alternate_b': '双周 B',
          'weekly': '周频', 'weekly_guarded': '周度检查＋换仓门槛'}
FORWARD_FREQUENCY = {'weekly_review': 'weekly_guarded'}


def monday(day):
    return day - timedelta(days=day.weekday())


def checkpoints(day, following):
    if following is None:
        return set()
    month_end = (day.year, day.month) != (following.year, following.month)
    week = monday(day)
    selected = {'monthly', 'weekly_guarded'} if month_end else set()
    if week != monday(following):
        offset = ((week - ANCHOR).days // 7) % 2
        selected.update(('weekly', 'weekly_guarded', 'alternate_a' if offset == 0 else 'alternate_b'))
    return selected


def prior_week(day, calendar):
    boundary = pd.Timestamp(monday(day.date()))
    position = calendar.searchsorted(boundary)
    return calendar[position - 1] if position else None


def guarded_trigger(account, current, prior, session, calendar):
    if prior is None or not account.get('last_signal') or not account['units']:
        return False
    last = pd.Timestamp(account['last_signal'])
    if len(calendar[(calendar > last) & (calendar <= session)]) < 5:
        return False
    held = set(account['units'])
    now = ordered_scores(current).index
    previous = ordered_scores(prior).index
    entries = set(now[:10]).intersection(previous[:10]) - held
    exits = set(now[15:]).intersection(previous[15:], held)
    return len(entries) >= 2 and len(exits) >= 2


def cadence_due(mode, day, points, account, scores, previous_scores, market_calendar):
    if account['pending']:
        return False
    if not account.get('last_signal'):
        # Everyone starts from the same monthly signal and the same available prices.
        return 'monthly' in points
    return mode in points and (mode != 'weekly_guarded' or 'monthly' in points or
                               guarded_trigger(account, scores, previous_scores, day, market_calendar))
