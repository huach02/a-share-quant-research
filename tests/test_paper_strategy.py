import sys
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_data import CHINA, next_session, session_quotes, verified_sessions
from paper_strategy import advance, initial_state, matched_control, new_account
from run_paper import forward


class PaperStrategyTest(unittest.TestCase):
    def test_session_quotes_exclude_suspensions_and_missing_prices(self):
        day = pd.Timestamp('2027-01-05')
        quotes = {
            code: pd.DataFrame({'open': [opening], 'close': [11.], 'volume': [volume]}, index=[day])
            for code, opening, volume in [('active', 10., 100.), ('paused', 10., 0.),
                                          ('missing_open', pd.NA, 100.), ('missing_volume', 10., float('nan'))]
        }
        self.assertEqual(session_quotes(quotes, day), {'active': (10., 11.)})

    def setUp(self):
        self.codes = [f'{index:06d}' for index in range(50)]
        self.scores = pd.Series(range(50), index=self.codes, dtype=float)
        self.prices = {code: (10., 10.) for code in self.codes}
        self.risk = pd.Series(1., index=self.codes)

    def test_freezes_quantities_and_waits_two_sessions_for_buys(self):
        state = initial_state('2026-12-31', 'test')
        advance(state, '2026-12-31', self.prices, self.prices, (self.scores, self.risk))
        self.assertEqual(set(state['books']['candidate']['targets']), set(state['books']['downside']['targets']))
        self.assertTrue(all(order['shares'] == 900 for order in state['books']['candidate']['pending']))
        advance(state, '2027-01-04', self.prices, self.prices)
        self.assertEqual(state['orders'], [])
        shifted = {code: (10.10, 10.20) for code in self.codes}
        advance(state, '2027-01-05', shifted, shifted)
        filled = [order for order in state['orders'] if order['book'] == 'candidate']
        self.assertEqual(len(filled), 10)
        self.assertTrue(all(order['date'] > order['signal'] and order['filled'] == 900 for order in filled))
        self.assertGreater(state['books']['candidate']['cash'], 0)
        snapshot = deepcopy(state)
        advance(state, '2027-01-05', shifted, shifted)
        self.assertEqual(state, snapshot)

    def test_price_protection_blocks_adverse_open(self):
        state = initial_state('2026-12-31', 'test')
        advance(state, '2026-12-31', self.prices, self.prices, (self.scores, self.risk))
        advance(state, '2027-01-04', self.prices, self.prices)
        too_high = {code: (10.50, 10.50) for code in self.codes}
        advance(state, '2027-01-05', too_high, too_high)
        self.assertTrue(state['orders'])
        self.assertTrue(all(order['filled'] == 0 for order in state['orders']))
        self.assertEqual(state['books']['candidate']['cash'], 100_000)

    def test_control_keeps_the_same_target_replacement_count(self):
        previous = matched_control(self.codes, {}, 10, '2026-12-31')
        new = matched_control(self.codes, previous, 3, '2027-01-29')
        self.assertEqual(len(new), 10)
        self.assertEqual(len(set(new).difference(previous)), 3)
        self.assertEqual(new, matched_control(self.codes, previous, 3, '2027-01-29'))

    def test_next_session_skips_new_year_market_closure(self):
        self.assertEqual(next_session(date(2026, 12, 31)), date(2027, 1, 4))
        self.assertEqual(next_session(date(2027, 1, 4)), date(2027, 1, 5))

    def test_pnl_reconciles_exit_retry_then_buy_at_the_same_open(self):
        state = initial_state('2027-01-04', 'test')
        exit_code, entry_code = self.codes[:2]
        account = new_account('retry_exit')
        account.update(cash=0., units={exit_code: 50.}, marks={exit_code: 20.})
        state['books'] = {'candidate': account}
        account['pending'] = [
            {'signal': '2026-12-31', 'code': exit_code, 'side': 'sell', 'shares': 100, 'all': True, 'wait': 1, 'ref': 10.},
            {'signal': '2026-12-31', 'code': entry_code, 'side': 'buy', 'shares': 100, 'all': False, 'wait': 2, 'ref': 7.},
        ]
        advance(state, '2027-01-04', {exit_code: (9.5, 9.7)}, {exit_code: (19., 19.4)})
        day1 = state['history'][-1]['books']['candidate']
        self.assertTrue(state['orders'][0]['retry_scheduled'])
        self.assertAlmostEqual(day1['pnl']['overnight'], -50.)
        self.assertAlmostEqual(day1['pnl']['intraday'], 20.)
        advance(state, '2027-01-05', {exit_code: (10., 10.1), entry_code: (7., 8.)},
                {exit_code: (20., 20.2), entry_code: (14., 16.)})
        self.assertEqual([order['side'] for order in state['orders'][1:]], ['sell', 'buy'])
        self.assertTrue(all(order['filled'] == 100 for order in state['orders'][1:]))
        day2 = state['history'][-1]['books']['candidate']
        self.assertAlmostEqual(day2['pnl']['overnight'], 30.)
        self.assertAlmostEqual(day2['pnl']['intraday'], 100.)
        self.assertAlmostEqual(day2['pnl']['fees'], sum(order['fee'] for order in state['orders'][1:]))
        self.assertAlmostEqual(day2['nav'] - day1['nav'], 130. - day2['pnl']['fees'])
        self.assertEqual(account['pending'], [])

    def test_calendar_rejects_omitted_sessions_and_requires_last_booked_close(self):
        current = date(2027, 1, 5)
        calendar = pd.to_datetime(['2026-12-31', '2027-01-04', '2027-01-05'])
        self.assertTrue(verified_sessions(calendar, current, '2026-12-31').equals(calendar[1:]))
        self.assertTrue(verified_sessions(calendar, current, None).equals(calendar[-1:]))
        with self.assertRaisesRegex(ValueError, '2027-01-04'):
            verified_sessions(calendar.delete(1), current, '2026-12-31')
        with self.assertRaisesRegex(ValueError, '2026-12-31'):
            verified_sessions(calendar[1:], current, '2026-12-31')
        with self.assertRaisesRegex(ValueError, '2027-01-01'):
            verified_sessions(calendar.insert(1, pd.Timestamp('2027-01-01')), current, '2026-12-31')

    def test_forward_gap_does_not_advance_pending_orders(self):
        state = initial_state('2026-12-31', 'forward')
        state.update(last='2026-12-31', anchors={'600000': ['2025-12-31', 10.]})
        state['books']['candidate']['pending'] = [{'code': '600000', 'wait': 1}]
        snapshot = deepcopy(state)
        index_data = pd.DataFrame({'close': [100., 101.]},
                                  index=pd.to_datetime(['2026-12-31', '2027-01-05']))
        with (patch('run_paper.adapt_forward_state', return_value=state),
              patch('run_paper.online_series', return_value=index_data) as index_quotes,
              patch('run_paper.online_quotes') as quotes,
              patch('run_paper.persist') as write):
            with self.assertRaisesRegex(ValueError, '2027-01-04'):
                forward(datetime(2027, 1, 5, 18, 1, tzinfo=CHINA))
            index_quotes.assert_called_once_with('sh000905', date(2025, 12, 31), date(2027, 1, 5))
            quotes.assert_not_called()
            write.assert_not_called()
        self.assertEqual(state, snapshot)


if __name__ == '__main__':
    unittest.main()
