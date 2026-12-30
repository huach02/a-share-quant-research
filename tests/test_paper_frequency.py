from datetime import date
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_data import next_session
from paper_frequency import cadence_due, checkpoints
from paper_strategy import advance, initial_state
from run_frequency_study import identify


class PaperFrequencyTest(unittest.TestCase):
    def test_exchange_holiday_and_biweekly_phase(self):
        close = date(2026, 12, 31)
        first = next_session(close)
        self.assertEqual(first, date(2027, 1, 4))
        self.assertTrue({'monthly', 'weekly', 'weekly_guarded'} <= checkpoints(close, first))
        earlier = checkpoints(date(2027, 1, 8), date(2027, 1, 11))
        later = checkpoints(date(2027, 1, 15), date(2027, 1, 18))
        self.assertEqual((earlier ^ later), {'alternate_a', 'alternate_b'})

    def test_gate_requires_two_persistent_stock_changes_and_respects_cooldown(self):
        codes = [f'{n:06d}' for n in range(30)]
        scores = pd.Series(range(30), index=codes)
        held = [*codes[22:], codes[1], codes[2]]
        calendar = pd.bdate_range('2027-01-04', '2027-01-15')
        close = pd.Timestamp('2027-01-15')
        account = {'units': dict.fromkeys(held, 1), 'pending': [], 'last_signal': '2027-01-08'}
        points = checkpoints(close.date(), date(2027, 1, 18))
        due = lambda prior: cadence_due('weekly_guarded', close, points, account, scores, prior, calendar)
        self.assertTrue(due(scores))
        self.assertFalse(due(-scores))
        account['last_signal'] = '2027-01-11'
        self.assertFalse(due(scores))
        account['last_signal'] = '2027-01-08'
        account['pending'] = [{'wait': 1}]
        self.assertFalse(due(scores))

    def test_weekly_account_only_creates_its_own_orders(self):
        state = initial_state('2027-01-08', 'forward')
        codes = [f'{n:06d}' for n in range(50)]
        scores = pd.Series(range(50), index=codes)
        ranks = (scores, pd.Series(1., index=codes))
        quotes = dict.fromkeys(codes, (10., 10.))
        advance(state, '2027-01-08', quotes, quotes, scheduled_ranks={'weekly_review': ranks})
        self.assertIsNone(state['last_signal'])
        self.assertEqual(len(state['books']['weekly_review']['pending']), 10)
        self.assertEqual(state['books']['candidate']['pending'], [])
        advance(state, '2027-01-11', quotes, quotes)
        self.assertEqual(state['orders'], [])
        advance(state, '2027-01-12', quotes, quotes)
        self.assertEqual(len(state['orders']), 10)
        self.assertEqual({order['book'] for order in state['orders']}, {'weekly_review'})

    def test_development_selects_before_review_and_rejects_unstable_choice(self):
        development = {'monthly': .03, 'alternate_a': .045, 'alternate_b': .02, 'weekly': .06, 'weekly_guarded': .04}
        review = {'monthly': .10, 'alternate_a': .12, 'alternate_b': .11, 'weekly': .08, 'weekly_guarded': .20}
        rows = [{'sample': sample, 'stage': stage, 'slippage': 20, 'strategy': key, 'net': net}
                for sample, stage, values in [('case_2025', 'selection', development), ('case_2026', 'review', review)]
                for key, net in values.items()]
        decision = identify(rows)
        self.assertEqual(decision['selection'], 'weekly')
        self.assertFalse(decision['passed'])


if __name__ == '__main__':
    unittest.main()
