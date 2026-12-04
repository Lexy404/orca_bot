"""Does a simple rule-based circuit breaker on top of the model protect better in crashes? Read-only.

Breaker = rule on past candles only (causal at the decision hour): when it fires, the hour is forced to CASH
(held for --hold hours after the last trigger). Variants form a small fixed grid; nothing is fitted on val/test.
Evaluated per data split (train = the model's own fitting data, val/test = out-of-sample):
  - share of hours in breaker state, precision lift for "crash within 24 h" (crash = --drop within 24 h),
  - crash detection: share of episodes with a trigger within onset+3 h, median share of the decline already done,
  - full-period compounded return of MODEL and MODEL+BREAKER: every hour in LP earns a flat fee yield (default: measured
    calm-period yield from the forward test), so the fees forgone while the breaker holds cash are charged to it.
Fees are a flat yield per active hour inside the capital path (--fee-pct), NOT modeled from Bybit volume (volume spikes in crashes make that meaningless, see crash_analysis.py).

Usage: python ml/circuit_breaker_test.py [--drop 0.06] [--weights PATH]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import NUM_FEATURES, SEQ_LEN, split_ranges
from dataset import CryptoTimeSeriesDataset
from model import OrcaCryptoTransformer
from forward_test import run_strategy
from crash_analysis import predict_all, regime_of, LOOKAHEAD, FEE_PCT_MODEL

FORCE_CASH_TREND = 0.90  # any value below CRITICAL_DROP_THRESHOLD makes run_strategy go to cash


def find_events(close, low, window_of, drop):
    n = len(close)
    fwd = np.full(n, np.nan)
    for t in range(n - LOOKAHEAD):
        fwd[t] = low[t + 1:t + 1 + LOOKAHEAD].min() / close[t] - 1.0
    cand = np.where((fwd <= -drop) & (window_of >= 0))[0]
    groups, cur = [], [cand[0]]
    for i in cand[1:]:
        if i - cur[-1] > LOOKAHEAD:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    ev = []
    for g in groups:
        t0, end = g[0], min(g[-1] + LOOKAHEAD, n - 1)
        ev.append((t0, t0 + 1 + int(np.argmin(low[t0 + 1:end + 1]))))
    return ev, fwd


def hold_filter(trig, hold):
    """Breaker state: fired within the last `hold` hours (hold=1 -> only the trigger hour itself)."""
    out = trig.copy()
    for k in range(1, hold):
        out[k:] |= trig[:-k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", type=float, default=0.06)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--variant", default=None, help="rule name for the detection section instead of the best-on-train one, e.g. 'dd24h<=-6%%'")
    ap.add_argument("--variant-hold", type=int, default=1)
    ap.add_argument("--placebo", type=int, default=0, help="N random circular shifts of each breaker signal to separate timing skill from simply being in LP less")
    ap.add_argument("--fee-pct", type=float, default=FEE_PCT_MODEL, help="assumed fee yield per active hour, %% of capital")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    csv = os.path.join(ROOT, "data", "sol_usdc_data.csv")
    raw = pd.read_csv(csv)
    ds = CryptoTimeSeriesDataset(csv_file=csv, history_len=SEQ_LEN)
    model = OrcaCryptoTransformer(num_features=NUM_FEATURES, seq_len=SEQ_LEN).to(device)
    model.load_state_dict(torch.load(args.weights or os.path.join(ROOT, "weights", "orca_transformer.pth"), map_location=device))
    model.eval()

    n = len(raw)
    close, low, high = raw.close.to_numpy(), raw.low.to_numpy(), raw.high.to_numpy()
    hi, lo, tr, window_of = predict_all(ds, model, device, n)
    reg = regime_of(np.nan_to_num(tr, nan=1.0))
    events, fwd_dd = find_events(close, low, window_of, args.drop)

    split = np.full(n, "none", dtype=object)
    for name, rg in split_ranges(len(ds)).items():
        in_rg = np.array([w >= 0 and w in rg for w in window_of])
        split[in_rg] = name

    # causal rule signals (use candles up to and including the decision candle)
    c = pd.Series(close)
    ret3, ret6 = c / c.shift(3) - 1, c / c.shift(6) - 1
    dd24 = c / pd.Series(high).rolling(25).max() - 1
    lr = np.log(c / c.shift(1))
    rvol6 = lr.rolling(6).std()
    spike = rvol6 / rvol6.rolling(168).median().shift(1)
    rules = {
        "ret3h<=-2%": (ret3 <= -0.02).to_numpy(), "ret3h<=-3%": (ret3 <= -0.03).to_numpy(),
        "ret6h<=-3%": (ret6 <= -0.03).to_numpy(), "ret6h<=-5%": (ret6 <= -0.05).to_numpy(),
        "dd24h<=-4%": (dd24 <= -0.04).to_numpy(), "dd24h<=-6%": (dd24 <= -0.06).to_numpy(),
        "volx3&ret3<0": ((spike >= 3) & (ret3 < 0)).to_numpy(),
    }

    def rows_for(sp, force):
        idx = [t for t in range(n - 1) if split[t] == sp]
        return [dict(time=raw.datetime[t], price=close[t], hi=hi[t], lo=lo[t],
                     trend=(FORCE_CASH_TREND if force[t] else tr[t]), n_high=high[t + 1], n_low=low[t + 1],
                     n_close=close[t + 1], bybit_vol=0.0, assumed_mult=0.0, pool_vol=0.0, pool_L=1.0) for t in idx]

    def pnl(sp, force):
        """Compounded return (%) of the split with a flat fee yield per ACTIVE hour, fees inside the capital path."""
        d = run_strategy(rows_for(sp, force), True, False, flat_fee_pct=args.fee_pct)
        active = int(d.regime.str.startswith("ACTIVE").sum())
        return (d.capital.iloc[-1] / 1000.0 - 1) * 100, active, len(d)

    none = np.zeros(n, dtype=bool)
    base = {sp: pnl(sp, none) for sp in ("train", "val", "test")}
    print(f"weights ok | crash = >= {args.drop:.0%} within {LOOKAHEAD} h | episodes: "
          f"{ {sp: sum(split[t0] == sp for t0, _ in events) for sp in ('train', 'val', 'test')} }")
    print(f"MODEL only (no breaker), compounded return % with fee yield {args.fee_pct}% per active hour: " +
          " | ".join(f"{sp} {base[sp][0]:+.1f} (LP {base[sp][1]}/{base[sp][2]} h)" for sp in base))
    print(f"\nDelta vs MODEL only, in percentage points, with fee yield (positive = breaker helps; compounded return of the whole split); "
          f"trig% = share of hours in breaker state; lift = P(crash<=24h | state) / base rate\n")
    print(f"{'variant':<16}{'hold':>5} | " + " | ".join(f"{sp:^26}" for sp in ("train", "val", "test")))
    res = []
    for name, sig in rules.items():
        for hold in (1, 6):
            trig = hold_filter(np.where(window_of < 0, False, sig), hold)
            cells, pn = [], {}
            for sp in ("train", "val", "test"):
                m = (split == sp) & ~np.isnan(fwd_dd)
                share = trig[m].mean()
                crash = fwd_dd[m] <= -args.drop
                lift = (crash[trig[m]].mean() / crash.mean()) if trig[m].any() else np.nan
                tot, act, ln = pnl(sp, trig)
                pn[sp] = tot - base[sp][0]
                cells.append(f"trig {share:5.1%} lift {lift:3.1f}x d{pn[sp]:+5.2f}")
            res.append((name, hold, pn, trig))
            print(f"{name:<16}{hold:>5} | " + " | ".join(f"{x:^26}" for x in cells))

    best = max(res, key=lambda r: r[2]["train"])
    print(f"\nbest on TRAIN by delta: {best[0]} hold {best[1]}h -> val {best[2]['val']:+.2f} pp, test {best[2]['test']:+.2f} pp")
    pos_v = sum(r[2]["val"] > 0 for r in res)
    pos_t = sum(r[2]["test"] > 0 for r in res)
    print(f"variants with positive delta: val {pos_v}/{len(res)}, test {pos_t}/{len(res)}")

    if args.placebo:
        rng = np.random.default_rng(42)
        print(f"\n== placebo: actual delta vs {args.placebo} random time-shifts of the same signal (val/test; fee yield {args.fee_pct}%) ==")
        print(f"{'variant':<16}{'hold':>5} | " + " | ".join(f"{sp + ': actual / placebo mean / pctile':^38}" for sp in ("val", "test")))
        for name, hold, pn, trig in res:
            cells = []
            for sp in ("val", "test"):
                sims = []
                for _ in range(args.placebo):
                    k = int(rng.integers(200, n - 200))
                    sims.append(pnl(sp, np.roll(trig, k))[0] - base[sp][0])
                cells.append(f"{pn[sp]:+7.2f} / {np.mean(sims):+7.2f} / {np.mean(np.array(sims) < pn[sp]):4.0%}")
            print(f"{name:<16}{hold:>5} | " + " | ".join(f"{x:^38}" for x in cells))

    if args.variant:
        best = next((r for r in res if r[0] == args.variant and r[1] == args.variant_hold), best)
    print("\n== crash detection: model CASH alone vs model CASH or breaker (best on train) ==")
    cash = (reg == "CASH") & (window_of >= 0)
    for label, state in (("model CASH", cash), (f"CASH or {best[0]}/{best[1]}h", cash | best[3])):
        for sp in ("train", "val", "test"):
            evs = [(t0, tz) for t0, tz in events if split[t0] == sp]
            lag, done, hit3 = [], [], 0
            for t0, tz in evs:
                hits = [t for t in range(t0, tz + 1) if state[t]]
                if hits:
                    lag.append(hits[0] - t0)
                    done.append(100 * (close[hits[0]] / close[t0] - 1))
                    hit3 += hits[0] - t0 <= 3
            print(f"{label:<28}{sp:<6} n={len(evs):>3} | trigger within onset+3h {hit3 / len(evs):4.0%}, before trough {len(lag) / len(evs):4.0%} | "
                  f"median lag {np.median(lag) if lag else float('nan'):4.1f} h | decline done at trigger {np.median(done) if done else float('nan'):5.1f}%")


if __name__ == "__main__":
    main()
