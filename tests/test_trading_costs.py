from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trading_costs import TradingCosts


class TradingCostsTest(unittest.TestCase):
    def test_asymmetric_tax_and_minimum_commission(self):
        model = TradingCosts(commission_bps=2.5, minimum_commission=5, slippage_bps=5)
        notionals = np.array([0, 10_000, 30_000])
        day = pd.Timestamp("2023-08-28")
        np.testing.assert_allclose(model.fees(notionals, day), [0, 10.10, 22.80])
        np.testing.assert_allclose(model.fees(notionals, day, selling=True), [0, 15.10, 37.80])
        old = pd.Timestamp("2022-04-28")
        np.testing.assert_allclose(model.fees(notionals, old, selling=True), [0, 20.20, 53.10])

    def test_buy_orders_reserve_minimum_fees(self):
        model = TradingCosts(commission_bps=2.5, minimum_commission=5, slippage_bps=5)
        orders, fees = model.size_buys(np.array([1000.0, 2000.0, 0.0]), 2000, pd.Timestamp("2025-01-03"))
        self.assertLessEqual(orders.sum() + fees.sum(), 2000)
        self.assertAlmostEqual(orders.sum() + fees.sum(), 2000)
        self.assertAlmostEqual(orders[1], 2 * orders[0])
        self.assertEqual(fees[-1], 0)


if __name__ == "__main__":
    unittest.main()
