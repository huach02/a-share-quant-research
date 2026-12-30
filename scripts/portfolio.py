"""Monthly long-only portfolio accounting on adjusted prices."""
import numpy as np
import pandas as pd

from lot_execution import allocate_leftover, reserve_entry_budget, restore_entry_funding


def ordered_scores(scores):
    return scores.sort_index().sort_values(ascending=False, kind="stable")


def select_names(rank, holdings, size, retain_rank, eligible_entries=None):
    keep = [code for code in rank[:retain_rank] if holdings.get(code, 0) > 1e-12][:size]
    available = [code for code in rank if code not in keep]
    if eligible_entries is not None:
        preferred = [code for code in available if code in eligible_entries or holdings.get(code, 0) > 1e-12]
        available = preferred + [code for code in available if code not in preferred]
    selected = keep + available[:size - len(keep)]
    if len(selected) != size:
        raise ValueError("Too few securities for a full target portfolio")
    return selected


def select_weights(scores, holdings, size, retain_rank, eligible_entries=None):
    rank = ordered_scores(scores.dropna()).index
    return pd.Series(1 / size, index=select_names(rank, holdings, size, retain_rank, eligible_entries))


def blend_weights(weights, preferences):
    preferences = preferences.reindex(weights.index)
    preferences = preferences.where(np.isfinite(preferences) & preferences.gt(0))
    if not preferences.notna().any():
        return weights
    preferences = preferences.fillna(preferences.median())
    return (weights + preferences / preferences.sum()) / 2


def skip_costly_maintenance(orders, fees, maintenance, bps):
    expensive = maintenance & (fees > orders * bps / 10_000)
    return orders.where(~expensive, 0)


def record_maintenance(audit, day, side, orders, fees, maintenance, allowed, nav):
    for code in orders.index[maintenance & orders.gt(0)]:
        audit.append({"date": day, "code": code, "side": side, "notional": orders[code], "fees": fees[code],
                      "skipped": allowed[code] == 0, "opening_nav": nav})


def simulate(bars, schedules, config, conversion, bps, *, equal_weight=False, retain=True,
             initial_cash=1.0, trading_costs=None, exposure=None, intents=None, entry_filter=None, sizing=None,
             target_rule=None, lot_values=None, lot_policy="down", lot_audit=None, lot_weight_cap=None,
             maintenance_fee_bps=None, maintenance_sides=("buy", "sell"), maintenance_drift=None,
             maintenance_audit=None, target_log=None, entry_budget=None, entry_audit=None):
    if lot_policy not in ("down", "recycle", "bounded"):
        raise ValueError(f"Unknown lot execution policy: {lot_policy}")
    if (lot_policy != "down" or lot_audit is not None or maintenance_fee_bps is not None) and (lot_values is None or trading_costs is None):
        raise ValueError("Lot cash checks require raw lot values and a fee schedule")
    if maintenance_fee_bps is not None and (lot_policy != "down" or lot_audit is not None):
        raise ValueError("Maintenance fee checks are compared against plain lot rounding")
    if maintenance_audit is not None and maintenance_fee_bps is None:
        raise ValueError("Maintenance order audits require a fee threshold")
    if entry_budget not in (None, "priority", "restore") or (entry_budget is not None and
            (lot_policy != "down" or lot_values is None or trading_costs is None or maintenance_fee_bps is None)):
        raise ValueError("Entry priority requires the normal lot path and a maintenance fee schedule")
    if entry_audit is not None and lot_values is None:
        raise ValueError("New-position amount audits require raw lot values")
    codes = list(bars)
    dates = next(iter(bars.values())).index
    opening = pd.DataFrame({code: bars[code]["open"].where(bars[code]["volume"].gt(0)) for code in codes})
    closing = pd.DataFrame({code: bars[code]["close"].where(bars[code]["volume"].gt(0)) for code in codes})
    mark = closing.ffill()
    prior = mark.shift(1)
    gap = opening.div(prior).sub(1)
    threshold = config["opening_gap_guard"]
    start = min(schedules)
    cash = initial_cash
    units = pd.Series(0.0, index=codes)
    rate = bps / 10000
    daily, executions = [], []
    for day in dates[dates >= start]:
        fees = traded = 0.0
        blocked = 0
        if conversion is not None and day == conversion[2]:
            old, new, _, ratio = conversion
            if units.at[old] > 0:
                units.at[new] += units.at[old] * ratio
                units.at[old] = 0.0
                executions.append({"date": day, "code": old, "action": "conversion", "notional": 0.0, "fee": 0.0})
        if day in schedules:
            price = opening.loc[day]
            held_value = units * price.fillna(prior.loc[day])
            if held_value[units.gt(0)].isna().any():
                raise ValueError(f"Could not mark existing holding on {day.date()}")
            nav_open = cash + held_value.sum()
            scores = schedules[day].dropna()
            if target_rule is not None:
                marked = (units * prior.loc[day]).fillna(0)
                previous_weights = marked / (cash + marked.sum())
                weights = target_rule(day, scores, previous_weights)
            elif equal_weight:
                weights = pd.Series(1 / len(scores), index=scores.index)
            else:
                cutoff = config["retain_rank"] if retain else config["target_names"]
                entries = entry_filter.get(day) if entry_filter is not None else None
                weights = select_weights(scores, units, config["target_names"], cutoff, entries)
            if sizing is not None and day in sizing:
                weights = blend_weights(weights, sizing[day])
            if target_log is not None:
                target_log[day] = weights.copy()
            gross = exposure.get(day, 1.0) if exposure is not None else 1.0
            if intents is not None:
                reference = prior.loc[day]
                marked = units * reference
                decision_nav = cash + marked.sum()
                requests = weights.reindex(codes, fill_value=0) * (decision_nav * gross) - marked.fillna(0)
                minimum = config.get("minimum_weight_change", 0.0) * decision_nav
                requests = requests.where(requests.abs().ge(minimum), 0).div(reference)
                for code, quantity in requests.dropna().items():
                    if abs(quantity) > 1e-10:
                        intents.append({"date": day, "code": code, "quantity": quantity,
                                        "previous_close": reference[code], "available_cash": cash})
            target_values = weights.reindex(codes, fill_value=0) * (nav_open * gross)
            delta = target_values - held_value.fillna(0)
            min_change = config.get("minimum_weight_change", 0.0) * nav_open
            delta = delta.where(delta.abs().ge(min_change), 0.0)
            can_buy = price.notna() & gap.loc[day].lt(threshold)
            can_sell = price.notna() & gap.loc[day].gt(-threshold)
            lot = None
            if lot_values is not None:
                raw_lot = lot_values.loc[day].reindex(codes)
                valid_lot = np.isfinite(raw_lot) & raw_lot.gt(0)
                can_buy &= valid_lot
                can_sell &= valid_lot
                lot = raw_lot.where(valid_lot, 1.0)
            sell = -delta.where(delta.lt(-1e-10) & can_sell, 0)
            buy = delta.where(delta.gt(1e-10) & can_buy, 0)
            if lot is not None:
                partial = sell.lt(held_value.fillna(0) - 1e-9)
                sell = sell.where(~partial, np.floor(sell / lot) * lot)
            if entry_budget is not None or entry_audit is not None:
                entry = held_value.fillna(0).le(1e-9) & buy.gt(0)
                new_orders = (np.floor(buy[entry] / lot[entry]) * lot[entry]).to_numpy()
            blocked = int((delta.gt(1e-10) & ~can_buy).sum() + (delta.lt(-1e-10) & ~can_sell).sum())
            if trading_costs is None:
                cash += float(sell.sum()) * (1 - rate)
                if buy.sum() > 0:
                    buy *= min(1.0, cash / (float(buy.sum()) * (1 + rate)))
                if lot is not None:
                    buy = np.floor(buy / lot) * lot
                cash -= float(buy.sum()) * (1 + rate)
                sell_fees = sell * rate
                buy_fees = buy * rate
            else:
                sell_fees = pd.Series(trading_costs.fees(sell.to_numpy(), day, selling=True), index=sell.index)
                if maintenance_fee_bps is not None:
                    maintenance = held_value.gt(0) & target_values.gt(0)
                    eligible = maintenance if maintenance_drift is None else maintenance & delta.abs().le(nav_open * maintenance_drift)
                    accepted = skip_costly_maintenance(sell, sell_fees, eligible, maintenance_fee_bps) if "sell" in maintenance_sides else sell
                    if entry_budget == "restore":
                        required = float(new_orders.sum() + trading_costs.fees(new_orders, day).sum())
                        accepted, _ = restore_entry_funding(sell, accepted, sell_fees, cash, required)
                    if maintenance_audit is not None:
                        record_maintenance(maintenance_audit, day, "sell", sell, sell_fees, maintenance, accepted, nav_open)
                    sell = accepted
                    sell_fees = sell_fees.where(sell.gt(0), 0)
                cash += float(sell.sum() - sell_fees.sum())
                buy_request = buy.to_numpy()
                if entry_budget is None:
                    buy_notional, buy_fee = trading_costs.size_buys(buy_request, cash, day)
                else:
                    buy_notional, buy_fee = reserve_entry_budget(buy_request, cash, lot.to_numpy(), entry.to_numpy(),
                                                               trading_costs, day)
                buy = pd.Series(buy_notional, index=buy.index)
                if lot is not None and entry_budget is None:
                    buy = np.floor(buy / lot) * lot
                    buy_fee = trading_costs.fees(buy.to_numpy(), day)
                    if lot_policy != "down" or lot_audit is not None:
                        lot_array = lot.to_numpy()
                        base_buy = buy.to_numpy()
                        room = None
                        if lot_weight_cap is not None:
                            room = (nav_open * lot_weight_cap - held_value.fillna(0)).clip(lower=0).to_numpy()

                        def alternative(wiggle):
                            return allocate_leftover(buy_request, base_buy, lot_array, cash, trading_costs, day,
                                                     room=room, wiggle=wiggle)

                        wiggle = .005 * nav_open
                        outcomes = {"down": (base_buy, buy_fee)}
                        for name, allowance in (("recycle", 0.0), ("bounded", wiggle)):
                            if lot_policy == name or lot_audit is not None:
                                outcomes[name] = alternative(allowance)
                        if lot_audit is not None:
                            for name, (notional, fee) in outcomes.items():
                                remaining = cash - notional.sum() - fee.sum()
                                marked = held_value.fillna(0).to_numpy() + notional - sell.to_numpy()
                                target_delta = abs(target_values.to_numpy() - marked).sum()
                                cash_gap = abs(remaining - nav_open * (1 - gross))
                                lot_audit.append({"date": day, "order_policy": name, "cash_left": remaining / nav_open,
                                                  "target_error": .5 * (target_delta + cash_gap) / nav_open,
                                                  "planned_buy": buy_request.sum(), "filled_buy": notional.sum(),
                                                  "sub_lot_buy": buy_request[buy_request < lot_array].sum(),
                                                  "unpriced_buy": delta.where(delta.gt(0) & ~can_buy, 0).sum(),
                                                  "buy_fees": fee.sum(), "buy_count": int(np.count_nonzero(notional))})
                        selected, buy_fee = outcomes[lot_policy]
                        buy = pd.Series(selected, index=buy.index)
                if maintenance_fee_bps is not None:
                    accepted = skip_costly_maintenance(buy, buy_fee, eligible, maintenance_fee_bps) if "buy" in maintenance_sides else buy
                    if maintenance_audit is not None:
                        record_maintenance(maintenance_audit, day, "buy", buy, pd.Series(buy_fee, index=buy.index),
                                           maintenance, accepted, nav_open)
                    buy = accepted
                    buy_fee = trading_costs.fees(buy.to_numpy(), day)
                buy_fees = pd.Series(buy_fee, index=buy.index)
                cash -= float(buy.sum() + buy_fees.sum())
            if entry_audit is not None:
                entry_audit.append({"date": day, "entry_planned": float(new_orders.sum()), "entry_filled": float(buy[entry].sum())})
            units += (buy - sell).div(price).fillna(0)
            if (units < -1e-10).any() or cash < -1e-10:
                raise ValueError("Long-only/cash constraint violated")
            units = units.clip(lower=0)
            cash = max(cash, 0)
            for side, values, costs in [("buy", buy, buy_fees), ("sell", sell, sell_fees)]:
                for code, notional in values[values > 1e-10].items():
                    executions.append({"date": day, "code": code, "action": side,
                                       "notional": notional, "fee": costs[code]})
            fees = float(buy_fees.sum() + sell_fees.sum())
            traded = float(buy.sum() + sell.sum()) / nav_open
        nav = cash + (units * mark.loc[day]).sum()
        daily.append({"date": day, "nav": nav, "cash_weight": cash / nav,
                      "gross_turnover": traded, "fees": fees, "blocked_orders": blocked,
                      "holdings": int(units.gt(1e-10).sum())})
    records = pd.DataFrame(daily).set_index("date")
    records["return"] = records["nav"].div(records["nav"].shift(1, fill_value=initial_cash)) - 1
    return records, pd.DataFrame(executions, columns=["date", "code", "action", "notional", "fee"])
