"""Allocate leftover buy cash in exchange lots after proportional funding."""
import numpy as np


def restore_entry_funding(planned, accepted, fees, cash, required):
    """Restore the cheapest suppressed sales until planned entries are funded."""
    result = accepted.copy()
    sale_fees = fees.where(accepted.gt(0), 0)
    funding = cash + result.sum() - sale_fees.sum()
    suppressed = planned.gt(0) & accepted.eq(0)
    ranked = (fees[suppressed] / planned[suppressed]).sort_values(kind="stable")
    for code in ranked.index:
        if funding >= required:
            break
        proceeds = planned[code] - fees[code]
        if proceeds <= 0:
            continue
        result[code] = planned[code]
        sale_fees[code] = fees[code]
        funding += proceeds
    return result, sale_fees


def reserve_entry_budget(requested, cash, lot, entry, costs, day):
    """Fund new positions first and round each funded group before spending the remainder."""
    orders = np.zeros_like(requested)
    fees = np.zeros_like(requested)
    for group in (entry, ~entry):
        rounded_target = np.floor(requested[group] / lot[group]) * lot[group]
        funded, _ = costs.size_buys(rounded_target, cash, day)
        orders[group] = np.floor(funded / lot[group]) * lot[group]
        fees[group] = costs.fees(orders[group], day)
        cash -= orders[group].sum() + fees[group].sum()
    return orders, fees


def allocate_leftover(target, funded, lot, cash, costs, day, *, room=None, wiggle=0.0):
    """Keep funding and position limits while minimizing local target error per yuan."""
    orders = funded.copy()
    room = target + wiggle if room is None else np.minimum(target + wiggle, room)
    fees = costs.fees(orders, day)
    available = cash - orders.sum() - fees.sum()
    if available < -1e-6:
        raise ValueError("Initial lot orders exceed available cash")

    while True:
        candidate = orders + lot
        next_fees = costs.fees(candidate, day)
        funding = lot + next_fees - fees
        improvement = lot * (2 * (target - orders) - lot)
        eligible = ((target > 0) & (candidate <= room + 1e-8) &
                    (funding <= available + 1e-8) & (improvement > 1e-8))
        if not eligible.any():
            return orders, fees
        row = int(np.argmax(np.where(eligible, improvement / funding, -np.inf)))
        orders[row] = candidate[row]
        fees[row] = next_fees[row]
        available -= funding[row]
