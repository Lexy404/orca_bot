"""Clean out-of-sample check of the rule-based circuit breakers on the snapshot period. Read-only.

The breaker rules and their candidates were chosen on historical data that ends 2026-11-14 (ml/circuit_breaker_test.py);
the snapshot period starts after it, so nothing here was used to pick them. Fees come from MEASURED pool volume and
active liquidity (same engine as ml/forward_test.py), not from a flat yield or a Bybit multiplier.

PRE-REGISTERED candidates (named before looking at this period): 'ret3h<=-2%' and 'dd24h<=-6%', both held 1 h.
All other variants are shown for transparency only (multiple-testing caution).

Reports: NET and its parts vs the model without breaker (whole period, weekly windows), a placebo test (random
circular time-shifts of the same signal), and crash-episode detection (model CASH vs breaker).

Usage: python ml/forward_breaker_test.py [--since ...] [--until ...] [--weights PATH] [--placebo 200] [--drop 0.05]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import CRITICAL_DROP_THRESHOLD, NUM_FEATURES, SEQ_LEN
from model import OrcaCryptoTransformer
from forward_test import BASE_CAPITAL_USD, build_rows, load_snapshots, run_strategy

FORCE_CASH_TREND = 0.90
PRE_REGISTERED = [("ret3h<=-2%", 1), ("dd24h<=-6%", 1)]
WEEKS = [("w1 ..11-21", None, "2026-11-22"), ("w2 11-22..11-28", "2026-11-22", "2026-11-29"), ("w3 11-29..", "2026-11-29", None)]


def signals(rows, cand):
    """Causal rule signals per row (same definitions as ml/circuit_breaker_test.py)."""
    c = pd.Series(cand.c.to_numpy())
    lr = np.log(c / c.shift(1))
    rvol6 = lr.rolling(6).std()
    spike = (rvol6 / rvol6.rolling(168).median().shift(1)).to_numpy()
    by_time = {int(t): i for i, t in enumerate(cand.time)}
    idx = np.array([by_time[int(pd.Timestamp(r["time"]).timestamp()) - 3600] for r in rows])
    ret3 = np.array([r["ret3"] for r in rows])
    ret6 = np.array([r["ret6"] for r in rows])
    dd24 = np.array([r["dd24"] for r in rows])
    return {
        "ret3h<=-2%": ret3 <= -0.02, "ret3h<=-3%": ret3 <= -0.03,
        "ret6h<=-3%": ret6 <= -0.03, "ret6h<=-5%": ret6 <= -0.05,
        "dd24h<=-4%": dd24 <= -0.04, "dd24h<=-6%": dd24 <= -0.06,
        "volx3&ret3<0": (np.nan_to_num(spike[idx], nan=0.0) >= 3) & (ret3 < 0),
    }


def hold_by_time(trig, times, hold_h):
    """State = a trigger fired within the last hold_h hours (by timestamp, robust to missing hours)."""
    out = np.zeros(len(trig), dtype=bool)
    last = None
    for i, (tr, t) in enumerate(zip(trig, times)):
        if tr:
            last = t
        out[i] = last is not None and (t - last) < hold_h * 3600
    return out


def with_override(rows, force):
    return [dict(r, trend=FORCE_CASH_TREND) if f else r for r, f in zip(rows, force)]


def result(rows, force):
    d = run_strategy(with_override(rows, force), True, True)
    pct = lambda x: 100.0 * x / BASE_CAPITAL_USD
    return dict(net=pct(d.net.sum()), fees=pct(d.fee.sum()), il=pct(d.il.sum()), costs=pct(-d.cost.sum()),
                active=int(d.regime.str.startswith("ACTIVE").sum()), n=len(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--since", default="2026-11-14 23:00")
    ap.add_argument("--until", default=None)
    ap.add_argument("--placebo", type=int, default=200)
    ap.add_argument("--drop", type=float, default=0.05, help="drawdown within 24 h that defines a crash episode")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = OrcaCryptoTransformer(num_features=NUM_FEATURES, seq_len=SEQ_LEN).to(device)
    model.load_state_dict(torch.load(args.weights or os.path.join(ROOT, "weights", "orca_transformer.pth"), map_location=device))
    model.eval()
    rows, cand = build_rows(model, device, load_snapshots(args.since, args.until))
    n = len(rows)
    times = np.array([pd.Timestamp(r["time"]).timestamp() for r in rows])
    sig = signals(rows, cand)
    none = np.zeros(n, dtype=bool)
    base = result(rows, none)
    first, last = rows[0], rows[-1]
    print(f"{n} decision hours {first['time']} .. {last['time']} UTC | price {first['price']:.2f} -> {last['n_close']:.2f} "
          f"({100 * (last['n_close'] / first['price'] - 1):+.1f}%) | fees from MEASURED pool volume/liquidity")
    print(f"MODEL only: NET {base['net']:+.2f}% (fees {base['fees']:+.2f}, IL {base['il']:+.2f}, costs {base['costs']:+.2f}), "
          f"LP {base['active']}/{base['n']} h\n")

    print("Delta of NET vs MODEL only, pp (positive = breaker helps)   [* = pre-registered]")
    print(f"{'variant':<15}{'hold':>5}  {'trig%':>6} {'LP h':>5} | {'dNET':>7} {'dFees':>7} {'dIL':>7} {'dCosts':>7} | "
          + " | ".join(f"{w[0]:>15}" for w in WEEKS))
    states = {}
    for name, s in sig.items():
        for hold in (1, 6):
            st = hold_by_time(s, times, hold)
            states[(name, hold)] = st
            r = result(rows, st)
            star = "*" if (name, hold) in PRE_REGISTERED else " "
            wk = []
            for _, lo, hi in WEEKS:
                m = np.array([(lo is None or r_["time"] >= pd.Timestamp(lo)) and (hi is None or r_["time"] < pd.Timestamp(hi))
                              for r_ in rows])
                sub = [x for x, k in zip(rows, m) if k]
                wk.append(result(sub, st[m])["net"] - result(sub, none[m])["net"])
            print(f"{star}{name:<14}{hold:>5}  {st.mean():6.1%} {r['active']:>5} | {r['net'] - base['net']:+7.2f} "
                  f"{r['fees'] - base['fees']:+7.2f} {r['il'] - base['il']:+7.2f} {r['costs'] - base['costs']:+7.2f} | "
                  + " | ".join(f"{x:+15.2f}" for x in wk))

    print(f"\n== placebo for the pre-registered rules: {args.placebo} random circular time-shifts of the same signal ==")
    rng = np.random.default_rng(42)
    for key in PRE_REGISTERED:
        st = states[key]
        actual = result(rows, st)["net"] - base["net"]
        sims = np.array([result(rows, np.roll(st, int(rng.integers(24, n - 24))))["net"] - base["net"]
                         for _ in range(args.placebo)])
        print(f"{key[0]:<12} hold {key[1]}h: actual {actual:+6.2f} pp | placebo mean {sims.mean():+6.2f}, "
              f"p5..p95 [{np.percentile(sims, 5):+.2f}, {np.percentile(sims, 95):+.2f}] | better than {np.mean(sims < actual):.0%} of shifts")

    # crash episodes on the full contiguous candle series
    close, low = cand.c.to_numpy(), cand.l.to_numpy()
    ctime = cand.time.to_numpy()
    fwd = np.full(len(cand), np.nan)
    for t in range(len(cand) - 24):
        fwd[t] = low[t + 1:t + 25].min() / close[t] - 1.0
    ev, cur = [], []
    for i in np.where(fwd <= -args.drop)[0]:
        if cur and i - cur[-1] > 24:
            ev.append(cur)
            cur = []
        cur.append(i)
    if cur:
        ev.append(cur)
    model_cash = np.array([r["trend"] < CRITICAL_DROP_THRESHOLD for r in rows])
    print(f"\n== crash episodes (>= {args.drop:.0%} drawdown within 24 h) ==")
    print("(lag = hours from onset to the first hour in state, onset = first hour with such a drop ahead; "
          "'done' = decline already realized at that hour)")
    ev = [g for g in ev if ctime[g[0]] + 3600 >= times[0]]  # onset must be inside the simulated period
    print(f"(episodes starting inside the simulated period: {len(ev)})")
    for g in ev:
        t0 = g[0]
        end = min(g[-1] + 24, len(cand) - 1)
        trough = t0 + 1 + int(np.argmin(low[t0 + 1:end + 1]))
        t_on, t_tr = ctime[t0], ctime[trough]
        sel = (times >= t_on - 6 * 3600) & (times <= t_tr + 3600)
        line = f"{pd.to_datetime(t_on + 3600, unit='s')} UTC depth {100 * (low[trough] / close[t0] - 1):5.1f}% over {trough - t0:>2} h |"
        for label, st in (("model CASH", model_cash), ("ret3h<=-2%/1h", states[("ret3h<=-2%", 1)]),
                          ("dd24h<=-6%/1h", states[("dd24h<=-6%", 1)])):
            hits = [i for i in np.where(sel & st)[0]]
            if hits:
                th = times[hits[0]]
                done = 100 * (close[int(np.searchsorted(ctime, th - 3600))] / close[t0] - 1) if th - 3600 >= t_on else 0.0
                line += f" {label}: lag {(th - 3600 - t_on) / 3600:+.0f} h done {done:.1f}% |"
            else:
                line += f" {label}: none |"
        print(line)
    print("\nNote: hours inside snapshot gaps are excluded from the simulation, so episodes may be partly uncovered.")


if __name__ == "__main__":
    main()
