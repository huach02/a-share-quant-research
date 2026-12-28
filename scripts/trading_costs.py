"""Cash costs for mainland A-share research, including per-order minimums."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


TRANSFER_FEE_CUT = pd.Timestamp("2022-04-29")
STAMP_DUTY_CUT = pd.Timestamp("2023-08-28")


@dataclass(frozen=True)
class TradingCosts:
    commission_bps: float
    minimum_commission: float
    slippage_bps: float

    def fees(self, notionals, day, *, selling=False):
        transfer_bps = 0.2 if day < TRANSFER_FEE_CUT else 0.1
        stamp_bps = (10 if day < STAMP_DUTY_CUT else 5) if selling else 0
        variable_rate = (transfer_bps + stamp_bps + self.slippage_bps) / 10_000
        commissions = np.maximum(notionals * self.commission_bps / 10_000, self.minimum_commission)
        return np.where(notionals > 0, commissions + notionals * variable_rate, 0.0)

    def size_buys(self, target, cash, day):
        """Scale orders together while reserving fees from available cash."""
        fees = self.fees(target, day)
        if target.sum() + fees.sum() <= cash:
            return target, fees
        if cash <= np.count_nonzero(target) * self.minimum_commission:
            return np.zeros_like(target), np.zeros_like(target)

        lower, upper = 0.0, 1.0
        for _ in range(40):
            scale = (lower + upper) / 2
            orders = target * scale
            if orders.sum() + self.fees(orders, day).sum() <= cash:
                lower = scale
            else:
                upper = scale
        orders = target * lower
        return orders, self.fees(orders, day)
