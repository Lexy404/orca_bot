"""How does the model react to past crashes? Read-only: loads weights and data/sol_usdc_data.csv, writes nothing.

Crash episode = hours t where the lowest low within the next 24 h is at least --drop below close[t]; consecutive such
hours (gap <= 24 h) form one episode and its first hour is the onset. For every episode we report, per data split
(the model was FITTED on train episodes, only val/test are out-of-sample):
  - first hour at/after the onset at which the regime was CASH / SKEW (lag in hours; negative = before the onset),
  - how much of the decline had already happened when CASH fired, and how much was still ahead,
  - segment PnL of MODEL vs ALWAYS-LP vs hold-SOL over [onset, onset + --horizon h] WITHOUT fees (Bybit volume spikes in
    a crash make 'volume x multiplier' fee models meaningless there), plus a rough fee estimate from measured yield.
Aggregates: detection rates, base rates of the regimes, and precision lift of the CASH signal.

Usage: python ml/crash_analysis.py [--drop 0.06] [--horizon 36] [--weights PATH] [--out events.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import (CRITICAL_DROP_THRESHOLD, MODERATE_DROP_THRESHOLD, NUM_FEATURES, SEQ_LEN, split_ranges)
from dataset import CryptoTimeSeriesDataset
from model import OrcaCryptoTransformer
from forward_test import run_strategy

LOOKAHEAD = 24  # hours scanned for the drawdown
# fee yield per ACTIVE hour measured by ml/forward_test.py on the 2026-11-15..19 snapshots (calm period), in % of capital
FEE_PCT_MODEL, FEE_PCT_LP = 0.0844, 0.0984


def predict_all(ds, model, device, n_candles):
    """Model output per decision candle index (NaN where no valid window exists)."""
    idx = ds.valid_indices(range(0, len(ds)))
    hi = np.full(n_candles, np.nan)
    lo = hi.copy()
    tr = hi.copy()
    window_of = np.full(n_candles, -1)
    with torch.no_grad():
        for s in range(0, len(idx), 512):
            chunk = idx[s:s + 512]
            b = [ds[i] for i in chunk]
            x = torch.stack([t[0] for t in b]).to(device)
            h = torch.stack([t[2] for t in b]).to(device)
            d = torch.stack([t[3] for t in b]).to(device)
            p = model(x, h, d).cpu().numpy()
            for i, row in zip(chunk, p):
                c = i + SEQ_LEN - 1
                hi[c], lo[c], tr[c] = row
                window_of[c] = i
    return hi, lo, tr, window_of


def regime_of(tr):
    return np.where(tr < CRITICAL_DROP_THRESHOLD, "CASH", np.where(tr < MODERATE_DROP_THRESHOLD, "SKEW", "NORMAL"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", type=float, default=0.06, help="drawdown within 24 h that defines a crash (0.06 = 6%%)")
    ap.add_argument("--horizon", type=int, default=36, help="hours simulated after each onset")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", default=None, help="optional CSV with one row per episode")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    csv = os.path.join(ROOT, "data", "sol_usdc_data.csv")
    raw = pd.read_csv(csv)
    ds = CryptoTimeSeriesDataset(csv_file=csv, history_len=SEQ_LEN)
    model = OrcaCryptoTransformer(num_features=NUM_FEATURES, seq_len=SEQ_LEN).to(device)
    wpath = args.weights or os.path.join(ROOT, "weights", "orca_transformer.pth")
    model.load_state_dict(torch.load(wpath, map_location=device))
    model.eval()

    n = len(raw)
    close, low, high = raw.close.to_numpy(), raw.low.to_numpy(), raw.high.to_numpy()
    vol_usd = (raw.volume * raw.close).to_numpy()
    hi, lo, tr, window_of = predict_all(ds, model, device, n)
    reg = regime_of(np.nan_to_num(tr, nan=1.0))

    # split label per candle index (via its window index)
    sr = split_ranges(len(ds))
    split = np.full(n, "gap", dtype=object)
    for name, rg in sr.items():
        for c in range(n):
            if window_of[c] >= 0 and window_of[c] in rg:
                split[c] = name
    split[window_of < 0] = "none"

    fwd_dd = np.full(n, np.nan)
    for t in range(n - LOOKAHEAD):
        fwd_dd[t] = low[t + 1:t + 1 + LOOKAHEAD].min() / close[t] - 1.0
    cand = np.where((fwd_dd <= -args.drop) & (window_of >= 0))[0]
    groups, cur = [], [cand[0]] if len(cand) else []
    for i in cand[1:]:
        if i - cur[-1] > LOOKAHEAD:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    if cur:
        groups.append(cur)

    events = []
    for g in groups:
        t0 = g[0]
        end = min(g[-1] + LOOKAHEAD, n - 1)
        trough = t0 + 1 + int(np.argmin(low[t0 + 1:end + 1]))
        depth = low[trough] / close[t0] - 1.0
        rec = dict(onset=raw.datetime[t0], split=split[t0], depth_pct=100 * depth, trough_in_h=trough - t0)
        for label in ("CASH", "SKEW"):
            hit = [t for t in range(max(t0 - 6, 0), trough + 1) if reg[t] == label and window_of[t] >= 0]
            rec[f"first_{label}_lag_h"] = (hit[0] - t0) if hit else np.nan
        tc = None
        hc = [t for t in range(t0, trough + 1) if reg[t] == "CASH"]
        if hc:
            tc = hc[0]
            rec["done_at_cash_pct"] = 100 * (close[tc] / close[t0] - 1.0)       # decline already realized
            rec["left_after_cash_pct"] = 100 * (low[trough] / close[tc] - 1.0)   # decline still ahead
        else:
            rec["done_at_cash_pct"] = rec["left_after_cash_pct"] = np.nan
        rec["cash_share_t0..trough"] = np.mean([reg[t] == "CASH" for t in range(t0, trough + 1) if window_of[t] >= 0])
        rec["trend_before6"] = np.nanmean(tr[max(t0 - 6, 0):t0 + 1])
        rec["trend_after6"] = np.nanmean(tr[t0 + 1:t0 + 7])
        # segment PnL, hours t0 .. t0+horizon-1 (decision at close[t], evaluation over candle t+1)
        seg_end = min(t0 + args.horizon, n - 2)
        rows = [dict(time=raw.datetime[t], price=close[t], hi=hi[t], lo=lo[t], trend=tr[t], n_high=high[t + 1],
                     n_low=low[t + 1], n_close=close[t + 1], bybit_vol=vol_usd[t + 1], assumed_mult=0.0,
                     pool_vol=0.0, pool_L=1.0) for t in range(t0, seg_end) if window_of[t] >= 0]
        if len(rows) >= args.horizon // 2:
            rm, rl = run_strategy(rows, True, False), run_strategy(rows, False, False)  # multiplier 0 -> no fees
            rec["model_exfee"] = rm.net.sum() / 10.0   # $1000 base -> percent
            rec["lp_exfee"] = rl.net.sum() / 10.0
            rec["model_active_h"] = int(rm.regime.str.startswith("ACTIVE").sum())
            rec["lp_active_h"] = len(rl)
        else:
            rec["model_exfee"] = rec["lp_exfee"] = np.nan
            rec["model_active_h"] = rec["lp_active_h"] = 0
        rec["hold_sol_pct"] = 100 * (close[seg_end] / close[t0] - 1.0)
        events.append(rec)
    ev = pd.DataFrame(events)
    if ev.empty:
        sys.exit("no crash episodes found for this --drop")

    print(f"weights {os.path.relpath(wpath, ROOT)} | candles {n} | crash = >= {args.drop:.0%} drawdown within {LOOKAHEAD} h | "
          f"episodes: {len(ev)} ({ev.split.value_counts().to_dict()})")
    show = ev[["onset", "split", "depth_pct", "trough_in_h", "first_CASH_lag_h", "first_SKEW_lag_h", "done_at_cash_pct",
               "left_after_cash_pct", "model_exfee", "lp_exfee", "hold_sol_pct"]].copy()
    show["onset"] = show["onset"].astype(str).str[:13]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print("\n== per split (medians; NaN-safe) ==")
    for sp, g in ev.groupby("split"):
        print(f"{sp:<6} n={len(g):>2} | CASH within onset+3h: {(g.first_CASH_lag_h <= 3).mean():4.0%}, before trough: "
              f"{g.first_CASH_lag_h.notna().mean():4.0%} | median CASH lag {g.first_CASH_lag_h.median():.1f} h | "
              f"decline done at CASH {g.done_at_cash_pct.median():.1f}% / left {g.left_after_cash_pct.median():.1f}% | "
              f"SKEW before trough {g.first_SKEW_lag_h.notna().mean():4.0%} | cash share in crash {g['cash_share_t0..trough'].mean():4.0%} | "
              f"trend 6h before -> after {g.trend_before6.mean():.4f} -> {g.trend_after6.mean():.4f}")
    print(f"\n== segment PnL over onset..onset+{args.horizon}h, % of $1000 (mean/median), WITHOUT fees = IL + price-move - costs ==")
    print(f"   (+fees estimate: measured calm-period yield per active hour, model {FEE_PCT_MODEL}% / always-LP {FEE_PCT_LP}%; "
          f"real fees in a crash are probably higher)")
    for sp, g in ev.groupby("split"):
        c = lambda col: f"{g[col].mean():+.2f}/{g[col].median():+.2f}"
        fm = (g.model_exfee + g.model_active_h * FEE_PCT_MODEL).agg(["mean", "median"])
        fl = (g.lp_exfee + g.lp_active_h * FEE_PCT_LP).agg(["mean", "median"])
        print(f"{sp:<6} no fees: MODEL {c('model_exfee')} | LP {c('lp_exfee')} | hold SOL {c('hold_sol_pct')}   "
              f"with est. fees: MODEL {fm['mean']:+.2f}/{fm['median']:+.2f} | LP {fl['mean']:+.2f}/{fl['median']:+.2f}")

    print("\n== base rates and precision of the CASH signal (all valid hours) ==")
    valid = window_of >= 0
    for sp in ("train", "val", "test"):
        m = valid & (split == sp) & ~np.isnan(fwd_dd)
        if not m.any():
            continue
        cash, crash = (reg == "CASH") & m, (fwd_dd <= -args.drop) & m
        skew = (reg == "SKEW") & m
        print(f"{sp:<6} hours {m.sum():>5} | CASH {cash.sum() / m.sum():5.1%} SKEW {skew.sum() / m.sum():5.1%} | "
              f"P(crash within 24h) all {crash.sum() / m.sum():5.1%}, after CASH {crash[cash].sum() / max(cash.sum(), 1):5.1%} "
              f"(lift {crash[cash].sum() / max(cash.sum(), 1) / max(crash.sum() / m.sum(), 1e-9):.1f}x), after SKEW "
              f"{crash[skew].sum() / max(skew.sum(), 1):5.1%}")
    if args.out:
        ev.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
