"""Range width and re-ranging policy on the snapshot period, with MEASURED pool volume/liquidity. Read-only.

Question: is hourly re-entry on the model's range the best way to hold a position, or do wider ranges and
re-ranging only when price leaves the range cost less? Same engine as ml/forward_test.py (CLMM math, fee model,
swap/gas costs, regimes from config), but positions are carried across hours when the policy says so.

Range sources: model range scaled by k around the price ('model xK') or a static +-w% range ('static +-W%').
Policies:  hourly      - close and reopen every active hour (what backtest / forward_test do)
           on_exit     - keep the position while the decision price is inside [pa, pb]; reopen only when it left
           on_exit_24h - like on_exit, plus a refresh every 24 h
The CASH regime (trend below the critical threshold) always closes the position; SKEW shifts a newly opened range.
Fees accrue on the position's liquidity and are collected on reopening (no compounding while holding).

The grid is exploratory (one 19-day period): look for effects that are consistent across the weekly windows.

Usage: python ml/range_policy_test.py [--since ...] [--until ...] [--weights PATH]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (CRITICAL_DROP_THRESHOLD, MODERATE_DROP_THRESHOLD, NUM_FEATURES, SEQ_LEN, skewed_bounds,
                    validate_bounds)
from model import OrcaCryptoTransformer
from backtest_historical import BASE_CAPITAL_USD, GAS_FEE_USD, SWAP_FEE_PCT, compute_clm_position, evaluate_clm_hour
from forward_test import build_rows, load_snapshots, run_strategy

WEEKS = [("w1 ..11-21", None, "2026-11-22"), ("w2 11-22..11-28", "2026-11-22", "2026-11-29"), ("w3 11-29..", "2026-11-29", None)]


def simulate(rows, src, policy):
    """src: ('model', k) or ('static', w). policy: 'hourly' | 'on_exit' | 'on_exit_24h'. Returns (hourly df, #reopens)."""
    cash = BASE_CAPITAL_USD
    pos = None            # dict(pa, pb, l, x, y, acc, age)
    reopens = 0
    out = []
    prev_t = None
    for r in rows:
        price, t = r["price"], pd.Timestamp(r["time"]).timestamp()
        contiguous = prev_t is not None and abs(t - prev_t - 3600) < 1
        prev_t = t
        trend = r["trend"]
        fee = il = inv = cost = 0.0
        regime, status = "ACTIVE", "-"

        def total_value():
            return cash if pos is None else pos["x"] * price + pos["y"] + pos["acc"]

        start_equity = total_value()
        go_cash = trend < CRITICAL_DROP_THRESHOLD
        if not go_cash:
            need = pos is None or policy == "hourly" or not contiguous or not (pos["pa"] < price < pos["pb"]) \
                or (policy == "on_exit_24h" and pos["age"] >= 24)
            if need:
                if src[0] == "model":
                    lo_c, hi_c = 1.0 - src[1] * (1.0 - r["lo"]), 1.0 + src[1] * (r["hi"] - 1.0)
                    raw_low, raw_high = price * lo_c, price * hi_c
                else:
                    raw_low, raw_high = price * (1.0 - src[1]), price * (1.0 + src[1])
                pa, pb = skewed_bounds(price, raw_low, raw_high) if trend < MODERATE_DROP_THRESHOLD else (raw_low, raw_high)
                try:
                    validate_bounds(pa, pb, price)
                except ValueError:
                    go_cash = True
        if go_cash:
            regime = "CASH"
            if pos is not None:
                tot = pos["x"] * price + pos["y"] + pos["acc"]
                cost = SWAP_FEE_PCT * pos["x"] * price + GAS_FEE_USD
                cash = tot - cost
                pos = None
            else:
                cost = 0.0
            out.append(dict(time=r["time"], regime=regime, status=status, fee=0.0, il=0.0, inv=0.0, cost=cost,
                            net=-cost, capital=cash))
            continue

        if need:
            held_sol = pos["x"] if pos is not None else 0.0
            capital = total_value()
            _, x_need, _ = compute_clm_position(price, pa, pb, capital)
            cost = SWAP_FEE_PCT * abs(held_sol - x_need) * price + GAS_FEE_USD * (2 if pos is not None else 1)
            capital -= cost
            l, x0, y0 = compute_clm_position(price, pa, pb, capital)
            pos = dict(pa=pa, pb=pb, l=l, x=x0, y=y0, acc=0.0, age=0)
            reopens += 1
            cash = 0.0
        # evaluate the hour on the position
        x0, y0, l, pa, pb = pos["x"], pos["y"], pos["l"], pos["pa"], pos["pb"]
        v0 = x0 * price + y0
        x1, y1, v1, hodl, il, fee = evaluate_clm_hour(r["n_close"], pa, pb, l, x0, y0, r["pool_vol"], r["n_high"],
                                                      r["n_low"], r["pool_L"])
        inv = hodl - v0
        pos["x"], pos["y"], pos["acc"], pos["age"] = x1, y1, pos["acc"] + fee, pos["age"] + 1
        status = "IN_RANGE" if (r["n_low"] >= pa and r["n_high"] <= pb) else ("OUT_HIGH" if r["n_high"] > pb else "OUT_LOW")
        equity = v1 + pos["acc"]
        out.append(dict(time=r["time"], regime=regime, status=status, fee=fee, il=il, inv=inv, cost=cost,
                        net=equity - start_equity, capital=equity))
        # price continuity: next row's decision price should equal n_close; positions are marked at the next decision price
    return pd.DataFrame(out), reopens


def summarize(d):
    pct = lambda x: 100.0 * x / BASE_CAPITAL_USD
    act = d.regime == "ACTIVE"
    return dict(net=pct(d.net.sum()), fees=pct(d.fee.sum()), il=pct(d.il.sum()), inv=pct(d.inv.sum()), costs=pct(-d.cost.sum()),
                active=int(act.sum()), inr=100.0 * (d.status == "IN_RANGE").sum() / max(int(act.sum()), 1), n=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--since", default="2026-11-14 23:00")
    ap.add_argument("--until", default=None)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = OrcaCryptoTransformer(num_features=NUM_FEATURES, seq_len=SEQ_LEN).to(device)
    model.load_state_dict(torch.load(args.weights or os.path.join(ROOT, "weights", "orca_transformer.pth"), map_location=device))
    model.eval()
    rows, _ = build_rows(model, device, load_snapshots(args.since, args.until))
    n = len(rows)
    first, last = rows[0], rows[-1]
    print(f"{n} decision hours {first['time']} .. {last['time']} UTC | price {first['price']:.2f} -> {last['n_close']:.2f} "
          f"({100 * (last['n_close'] / first['price'] - 1):+.1f}%) | measured fees | hold SOL "
          f"{100 * (last['n_close'] / first['price'] - 1):+.2f}%, hold USDC 0.00%")

    # regression: the simulator must reproduce run_strategy for 'model x1, hourly'
    ref = run_strategy(rows, True, True)
    sim, _ = simulate(rows, ("model", 1.0), "hourly")
    print(f"regression  run_strategy NET {100 * ref.net.sum() / BASE_CAPITAL_USD:+.3f}% (fees {100 * ref.fee.sum() / BASE_CAPITAL_USD:+.2f}, "
          f"costs {-100 * ref.cost.sum() / BASE_CAPITAL_USD:+.2f})  vs  simulate NET {summarize(sim)['net']:+.3f}% "
          f"(fees {summarize(sim)['fees']:+.2f}, costs {summarize(sim)['costs']:+.2f})\n")

    sources = [("model x1", ("model", 1.0)), ("model x1.5", ("model", 1.5)), ("model x2", ("model", 2.0)), ("model x3", ("model", 3.0)),
               ("static +-1.5%", ("static", 0.015)), ("static +-3%", ("static", 0.03)), ("static +-5%", ("static", 0.05))]
    policies = ["hourly", "on_exit", "on_exit_24h"]
    print(f"{'range':<15}{'policy':<12}{'reopen':>6}{'LP h':>5}{'in-rng':>7} | {'fees':>7}{'IL':>8}{'price':>7}{'costs':>7} | {'NET':>7} | "
          + " | ".join(f"{w[0]:>15}" for w in WEEKS))
    table = []
    for sname, src in sources:
        for pol in policies:
            d, reo = simulate(rows, src, pol)
            s = summarize(d)
            wk = []
            for _, lo, hi in WEEKS:
                sub = [r for r in rows if (lo is None or r["time"] >= pd.Timestamp(lo)) and (hi is None or r["time"] < pd.Timestamp(hi))]
                wk.append(summarize(simulate(sub, src, pol)[0])["net"])
            table.append((sname, pol, s["net"], wk))
            print(f"{sname:<15}{pol:<12}{reo:>6}{s['active']:>5}{s['inr']:>6.0f}% | {s['fees']:+7.2f}{s['il']:+8.2f}{s['inv']:+7.2f}{s['costs']:+7.2f} | "
                  f"{s['net']:+7.2f} | " + " | ".join(f"{x:+15.2f}" for x in wk))
    best = max(table, key=lambda r: r[2])
    pos_weeks = [r for r in table if all(x > 0 for x in r[3])]
    print(f"\nbest NET: {best[0]} / {best[1]} {best[2]:+.2f}% (weekly {', '.join(f'{x:+.2f}' for x in best[3])})")
    print(f"variants positive in all three weeks: {[(r[0], r[1]) for r in pos_weeks] or 'none'}")


if __name__ == "__main__":
    main()
