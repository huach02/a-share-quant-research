from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_execution_validation import delay_weights, order_events


class ExecutionValidationTest(unittest.TestCase):
    def test_delay_counts_trading_sessions_across_a_holiday(self):
        trading = pd.to_datetime(["2025-01-24", "2025-01-27", "2025-02-05", "2025-02-06", "2025-02-07"])
        target = pd.Series({"A": .6, "B": .4})
        shifted = delay_weights({trading[1]: target}, trading, 3)
        self.assertEqual(list(shifted), [trading[4]])
        pd.testing.assert_series_equal(shifted[trading[4]], target)

    def test_local_sell_counterfactual_uses_sell_sign_and_actual_fees(self):
        trading = pd.bdate_range("2025-04-01", periods=2)
        prices = pd.DataFrame({"A": [10.0, 9.5], "B": [10.0, 10.5]}, index=trading)
        orders = [{"date": trading[0], "code": "A", "side": "sell", "notional": 100.0, "fees": 5.0}]
        record, = order_events(orders, prices, None, trading[-1])
        self.assertEqual(record["horizon"], 1)
        self.assertAlmostEqual(record["net_trade_value"], 0)
        self.assertAlmostEqual(record["net_relative_value"], 0)
