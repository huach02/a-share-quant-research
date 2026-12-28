import sys
from copy import deepcopy
from datetime import date
from pathlib import Path
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_data import next_session, trading_month_end
from paper_strategy import advance, initial_state, matched_control


class PaperStrategyTest(unittest.TestCase):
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
        self.assertTrue(trading_month_end(date(2026, 12, 31)))
        self.assertEqual(next_session(date(2026, 12, 31)), date(2027, 1, 4))
        self.assertEqual(next_session(date(2027, 1, 4)), date(2027, 1, 5))


if __name__ == '__main__':
    unittest.main()
