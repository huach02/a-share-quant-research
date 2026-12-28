"""Exchange-session schedules for fair cadence comparisons."""
from datetime import date, timedelta

import pandas as pd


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
    week_end = monday(day) != monday(following)
    selected = {'monthly', 'weekly_guarded'} if month_end else set()
    if week_end:
        offset = ((monday(day) - ANCHOR).days // 7) % 2
        selected.update(('weekly', 'weekly_guarded', 'alternate_a' if offset == 0 else 'alternate_b'))
    return selected


def prior_week(day, calendar):
    boundary = pd.Timestamp(monday(day.date()))
    earlier = calendar[calendar < boundary]
    return earlier[-1] if len(earlier) else None


def guarded_trigger(account, current, prior, session, calendar):
    if prior is None or not account.get('last_signal') or not account['units']:
        return False
    last = pd.Timestamp(account['last_signal'])
    if len(calendar[(calendar > last) & (calendar <= session)]) < 5:
        return False
    held = set(account['units'])
    now = current.sort_index().sort_values(ascending=False, kind='stable')
    previous = prior.sort_index().sort_values(ascending=False, kind='stable')
    entries = set(now.iloc[:10].index).intersection(previous.iloc[:10].index) - held
    exits = set(now.iloc[15:].index).intersection(previous.iloc[15:].index, held)
    return len(entries) >= 2 and len(exits) >= 2


def cadence_due(mode, day, following, account, scores, previous_scores, market_calendar):
    if account['pending']:
        return False
    if not account.get('last_signal'):
        # Everyone starts from the same monthly signal and the same available prices.
        return 'monthly' in checkpoints(day.date(), following)
    points = checkpoints(day.date(), following)
    if mode not in points:
        return False
    return (mode != 'weekly_guarded' or 'monthly' in points or
            guarded_trigger(account, scores, previous_scores, day, market_calendar))
