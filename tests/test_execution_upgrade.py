from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_strategy import advance, initial_state, new_account, plan
from run_execution_upgrade import book_intents


class ExecutionUpgradeTest(unittest.TestCase):
    def test_rounding_moves_towards_target_and_respects_overshoot_cap(self):
        account = new_account()
        weights = {'000001': .095}
        acceptable = {'000001': (19.50, 19.50)}
        self.assertEqual(plan(account, '2026-12-31', weights, acceptable, acceptable)[0]['shares'], 400)
        account['execution'] = 'near_lot'
        self.assertEqual(plan(account, '2026-12-31', weights, acceptable, acceptable)[0]['shares'], 500)
        too_expensive = {'000001': (20.80, 20.80)}
        self.assertEqual(plan(account, '2026-12-31', weights, too_expensive, too_expensive)[0]['shares'], 400)

    def test_buy_retry_keeps_original_limit_and_matches_once(self):
        codes = [f'{number:06d}' for number in range(50)]
        scores = pd.Series(range(50), index=codes)
        prices = dict.fromkeys(codes, (10., 10.))
        state = initial_state('2026-12-31', 'test')
        state['books'] = {'candidate': new_account(), 'retry_buy': {**new_account(), 'execution': 'retry_buy'}}
        advance(state, '2026-12-31', prices, prices, (scores, pd.Series(1., index=codes)))
        advance(state, '2027-01-04', prices, prices)
        early = dict.fromkeys(codes, (10.50, 10.35))
        advance(state, '2027-01-05', early, early)
        self.assertEqual(len(state['books']['retry_buy']['pending']), 10)
        self.assertTrue(all(order['ref'] == 10. for order in state['books']['retry_buy']['pending']))
        late = dict.fromkeys(codes, (10.10, 10.10))
        late[codes[-1]] = (10.50, 10.50)
        advance(state, '2027-01-06', late, late)
        advance(state, '2027-01-07', prices, prices)
        filled = [order for order in state['orders'] if order['filled']]
        self.assertEqual(len(filled), 9)
        self.assertTrue(all(order['retried'] and order['date'] == '2027-01-06' for order in filled))
        self.assertEqual(state['books']['retry_buy']['pending'], [])
        intents = book_intents(state, 'retry_buy')
        self.assertEqual(len(intents), 10)
        self.assertTrue(all(intent['attempts'] == 2 for intent in intents))
        self.assertAlmostEqual(sum(intent['filled_value'] for intent in intents), 9 * 9000)


if __name__ == '__main__':
    unittest.main()
