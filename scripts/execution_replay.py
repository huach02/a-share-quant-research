"""Replay the same frozen order batch under several five-minute execution rules."""
import numpy as np
import pandas as pd


POLICIES = {"open": "开盘", "later": "整批延后", "buy_gap": "仅不利高开买单延后",
            "both_gap": "不利跳空买卖单延后"}


def choose_windows(gap, quantities, policy, threshold):
    if policy in ("open", "later"):
        return pd.Series(policy, index=gap.index)
    adverse = (np.sign(quantities) * gap).ge(threshold)
    if policy == "buy_gap":
        adverse &= quantities.gt(0)
    return pd.Series(np.where(adverse, "later", "open"), index=gap.index)


def replay_batch(intents, panel, date, cost, policy, threshold=.005, participation=.05, lot_size=0):
    """Fill one window per order, release sales before purchases in that window."""
    orders = intents.set_index("code").copy()
    quotes = pd.DataFrame([panel[code].loc[date] for code in orders.index], index=orders.index)
    previous = quotes["previous"].where(quotes["previous"].gt(0))
    reference = previous.fillna(orders["previous_close"])
    orders["quantity"] *= orders["previous_close"].div(reference)
    if lot_size:
        orders["quantity"] = np.sign(orders["quantity"]) * (orders["quantity"].abs() // lot_size) * lot_size
    orders["arrival"] = quotes["first"].where(previous.notna()).fillna(reference)
    gap = orders["arrival"].div(reference).sub(1)
    orders["slot"] = choose_windows(gap, orders["quantity"], policy, threshold)
    orders["executed"] = 0.0
    orders["price"] = np.nan
    orders["fee"] = 0.0
    orders["quoted"] = False
    cash = float(orders["available_cash"].iloc[0])

    for slot in ("open", "later"):
        price = quotes[f"{slot}_vwap"].where(previous.notna())
        max_units = quotes[f"{slot}_volume"].mul(participation)
        # A nearly flat window after a large adverse move is conservatively unavailable.
        flat = np.isclose(quotes[f"{slot}_high"], quotes[f"{slot}_low"], atol=.001, rtol=0)
        restricted = (np.sign(orders["quantity"]) * gap).ge(.095) & flat
        eligible = orders["slot"].eq(slot) & price.gt(0) & max_units.gt(0) & ~restricted
        target = orders["quantity"].abs().clip(upper=max_units).where(eligible, 0.0)
        if lot_size:
            target = (target // lot_size) * lot_size
        sell = orders["quantity"].lt(0) & eligible
        buy = orders["quantity"].gt(0) & eligible
        sell_notional = (target[sell] * price[sell]).to_numpy(dtype=float)
        sell_fee = cost.fees(sell_notional, date, selling=True)
        proceeds = sell_notional - sell_fee
        valid_sale = proceeds >= 0
        cash += float(proceeds[valid_sale].sum())
        orders.loc[sell, "executed"] = -target[sell].to_numpy() * valid_sale
        orders.loc[sell, "fee"] = sell_fee * valid_sale
        buy_notional, buy_fee = cost.size_buys((target[buy] * price[buy]).to_numpy(dtype=float), cash, date)
        buy_price = price[buy].to_numpy(dtype=float)
        buy_units = buy_notional / buy_price
        if lot_size:
            # Round down after allocating cash and recalculate fees on the actual order.
            planned = target[buy].to_numpy(dtype=float)
            buy_units = np.where(buy_notional >= planned * buy_price, planned, np.floor(buy_units / lot_size) * lot_size)
            buy_notional = buy_units * buy_price
            buy_fee = cost.fees(buy_notional, date)
        orders.loc[buy, "executed"] = buy_units
        orders.loc[buy, "fee"] = buy_fee
        cash -= float(buy_notional.sum() + buy_fee.sum())
        orders.loc[eligible, "price"] = price[eligible]
        orders.loc[orders["slot"].eq(slot), "quoted"] = price.notna()

    if cash < -1e-6 or orders["executed"].abs().gt(orders["quantity"].abs() + 1e-8).any():
        raise ValueError("Execution replay exceeded frozen orders or funded cash")
    missing_mark = quotes["cutoff"].isna() | previous.isna()
    mark = quotes["cutoff"].where(previous.notna()).fillna(orders["arrival"])
    orders["target_value"] = orders["quantity"].abs() * orders["arrival"]
    orders["executed_value"] = orders["executed"].abs() * orders["arrival"]
    orders["filled_cost"] = orders["executed"] * (orders["price"].fillna(orders["arrival"]) - orders["arrival"]) + orders["fee"]
    orders["missed_cost"] = (orders["quantity"] - orders["executed"]) * (mark - orders["arrival"])
    orders["missing_mark"] = missing_mark
    orders["policy"] = policy
    return orders.reset_index()
