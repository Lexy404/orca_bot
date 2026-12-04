"""Forward test on the snapshot period: model decisions on fresh candles, fees from MEASURED pool volume.

Read-only: loads weights (never writes them), reads data/pool_snapshots.csv, downloads public Bybit candles on the
fly (data/sol_usdc_data.csv untouched). Candles after the training data end are out-of-sample by construction.

Per hour boundary T (UTC), exactly like the live path:
  features from the last MIN_LIVE_CANDLES closed candles ending at T, price = close at T, model -> regime/bounds,
  the position is evaluated over [T, T+1h] with the shared CLMM/fee code of backtest_historical.py.
Measured inputs: pool volume and active liquidity per hour, from the fee_growth / liquidity deltas of the snapshots
(cumulative volume linearly interpolated onto hour boundaries). Fee model, costs and regime thresholds are the
backtest's; only volume and liquidity differ (--assumed-multiplier / POOL_ACTIVE_LIQUIDITY give the old assumption).

Usage: python ml/forward_test.py [--weights PATH] [--since "2026-11-14 23:00"] [--out forward_hours.csv]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT))  # analyze_pool_volume.py lives in the project root

from config import (CRITICAL_DROP_THRESHOLD, MIN_LIVE_CANDLES, MODERATE_DROP_THRESHOLD, NUM_FEATURES, SEQ_LEN,
                    skewed_bounds, validate_bounds)
from dataset import build_single_window_features
from model import OrcaCryptoTransformer
from backtest_historical import (BASE_CAPITAL_USD, GAS_FEE_USD, POOL_ACTIVE_LIQUIDITY, SWAP_FEE_PCT,
                                 compute_clm_position, evaluate_clm_hour)
import analyze_pool_volume as apv

SQRT_DECIMALS = float(np.sqrt(1e9 * 1e6))  # SOL 9 and USDC 6 decimals: human L = L_raw / sqrt(10^9 * 10^6)


def epoch(ts: pd.Series) -> np.ndarray:
    return ((ts - pd.Timestamp("1970-01-01")).dt.total_seconds()).to_numpy()


def measured_hours(snap: pd.DataFrame):
    """Pool volume (USD), mean active liquidity (human units) and a validity flag per full UTC hour.

    Cumulative volume is interpolated onto hour boundaries. Hours that overlap a snapshot interval longer than
    apv.MAX_GAP_MIN (missed snapshots) are flagged invalid: the total volume of such an interval is known, its hourly
    split is not.
    """
    iv = apv.pool_volume(snap, max_gap_min=float("inf"))  # keep long intervals so the cumulative volume stays exact
    t_start, t_end = epoch(iv["start"]), epoch(iv["end"])
    cum = np.concatenate([[0.0], np.cumsum(iv["pool_usd"].to_numpy())])
    t_all = np.concatenate([[t_start[0]], t_end])
    t_snap = epoch(snap["ts_utc"])
    l_snap = snap["liquidity_raw"].to_numpy() / SQRT_DECIMALS
    first = int(np.ceil(t_all[0] / 3600) * 3600)
    last = int(np.floor(t_all[-1] / 3600) * 3600)
    bounds = np.arange(first, last + 1, 3600)
    cum_b = np.interp(bounds, t_all, cum)
    vol = np.diff(cum_b)
    mid = bounds[:-1] + 1800
    liq = np.interp(mid, t_snap, l_snap)
    long_iv = (t_end - t_start) > apv.MAX_GAP_MIN * 60
    valid = np.array([not (long_iv & (t_start < b + 3600) & (t_end > b)).any() for b in bounds[:-1]])
    return bounds[:-1], vol, liq, valid


def run_strategy(rows, use_regimes, measured, flat_fee_pct=None):
    """Backtest-identical hour loop. measured: True -> pool volume/L from snapshots, else Bybit x multiplier / fixed L.
    flat_fee_pct: if set, fees of an active hour = this % of the capital at entry (overrides the volume-based fee)."""
    capital, held_sol, prev_active = BASE_CAPITAL_USD, 0.0, False
    out = []
    for r in rows:
        price = r["price"]
        pred_high, pred_low = price * r["hi"], price * r["lo"]
        go_cash, regime = False, "ACTIVE_LP (NORMAL)"
        if use_regimes and r["trend"] < CRITICAL_DROP_THRESHOLD:
            go_cash = True
        elif use_regimes and r["trend"] < MODERATE_DROP_THRESHOLD:
            regime = "ACTIVE_LP (SKEWED_DOWN)"
            pa, pb = skewed_bounds(price, pred_low, pred_high)
        else:
            pa, pb = pred_low, pred_high
        if not go_cash:
            try:
                validate_bounds(pa, pb, price)
            except ValueError:
                go_cash = True
        start = capital
        fee = il = cost = inv = 0.0
        status = "CASH"
        if go_cash:
            regime = "CASH"
            cost = SWAP_FEE_PCT * held_sol * price + (GAS_FEE_USD if prev_active else 0.0)
            capital -= cost
            held_sol, prev_active = 0.0, False
        else:
            status = "IN_RANGE" if (r["n_low"] >= pa and r["n_high"] <= pb) else ("OUT_HIGH" if r["n_high"] > pb else "OUT_LOW")
            _, x_need, _ = compute_clm_position(price, pa, pb, capital)
            cost = SWAP_FEE_PCT * abs(held_sol - x_need) * price + GAS_FEE_USD * (2 if prev_active else 1)
            capital -= cost
            l, x0, y0 = compute_clm_position(price, pa, pb, capital)
            vol = r["pool_vol"] if measured else r["bybit_vol"] * r["assumed_mult"]
            liq = r["pool_L"] if measured else POOL_ACTIVE_LIQUIDITY
            x1, y1, v1, hodl, il, fee = evaluate_clm_hour(r["n_close"], pa, pb, l, x0, y0, vol, r["n_high"], r["n_low"], liq)
            if flat_fee_pct is not None:
                fee = capital * flat_fee_pct / 100.0
            inv = hodl - capital  # price-move PnL of the tokens held at entry (x0*p1 + y0 - capital)
            capital, held_sol, prev_active = v1 + fee, x1, True
        out.append(dict(time=r["time"], regime=regime, status=status, fee=fee, il=il, inv=inv, cost=cost,
                        net=capital - start, capital=capital))
    return pd.DataFrame(out)


def summarize(name, d):
    act = d.regime.str.startswith("ACTIVE")
    n_act = int(act.sum())
    pct = lambda x: 100.0 * x / BASE_CAPITAL_USD
    per = (lambda x: 100.0 * x / (BASE_CAPITAL_USD * max(n_act, 1)))
    in_rate = 100.0 * (d.status == "IN_RANGE").sum() / max(n_act, 1)
    print(f"{name:<34} active {n_act:>3}/{len(d)} | in-range {in_rate:4.0f}% | fees {pct(d.fee.sum()):+6.2f}% "
          f"IL {pct(d.il.sum()):+6.2f}% price-move {pct(d.inv.sum()):+6.2f}% costs {pct(-d.cost.sum()):+6.2f}% "
          f"| NET {pct(d.net.sum()):+6.2f}% | fees+IL+costs {pct(d.fee.sum() + d.il.sum() - d.cost.sum()):+6.2f}% "
          f"| per active h: fee {per(d.fee.sum()):+.4f}% IL {per(d.il.sum()):+.4f}% cost {per(-d.cost.sum()):+.4f}%")


def load_snapshots(since, until=None):
    snap = pd.read_csv(os.path.join(ROOT, "data", "pool_snapshots.csv"), parse_dates=["ts_utc"])
    snap = snap[snap.ts_utc >= pd.Timestamp(since)]
    if until:
        snap = snap[snap.ts_utc <= pd.Timestamp(until)]
    return snap.reset_index(drop=True)


def build_rows(model, device, snap, assumed_mult=3.5):
    """One dict per valid decision hour: model output, next-candle outcome, measured pool volume / liquidity and
    causal price signals (ret3, ret6, dd24 = close vs the 24 h high) for rule-based overlays. Returns (rows, candles)."""
    h_start, pool_vol, pool_L, h_valid = measured_hours(snap)
    t0, t1 = pd.to_datetime(h_start[0], unit="s"), pd.to_datetime(h_start[-1] + 3600, unit="s")

    cand = apv.fetch_bybit(t0 - pd.Timedelta(hours=MIN_LIVE_CANDLES + 5), t1 + pd.Timedelta(hours=1))
    cand = cand[cand.cend <= t1].reset_index(drop=True)  # closed candles only
    cand["time"] = (cand.t / 1000).astype(np.int64)
    by_time = {int(t): i for i, t in enumerate(cand.time)}

    rows = []
    for T, pv, pl, ok in zip(h_start, pool_vol, pool_L, h_valid):
        if not ok:
            continue  # hour inside a snapshot gap: hourly volume unknown
        i_last, i_next = by_time.get(int(T) - 3600), by_time.get(int(T))
        if i_last is None or i_next is None or i_last + 1 < MIN_LIVE_CANDLES:
            continue
        window = cand.iloc[i_last + 1 - MIN_LIVE_CANDLES:i_last + 1]
        if (np.diff(window.time.to_numpy()) != 3600).any():
            continue
        candles = [dict(time=int(w.time), open=w.o, high=w.h, low=w.l, close=w.c, volume=w.vol) for w in window.itertuples()]
        x_np, hours, days, base_price = build_single_window_features(candles)
        with torch.no_grad():
            p = model(torch.tensor(x_np, dtype=torch.float32).unsqueeze(0).to(device),
                      torch.tensor(hours, dtype=torch.long).unsqueeze(0).to(device),
                      torch.tensor(days, dtype=torch.long).unsqueeze(0).to(device))[0].cpu().numpy()
        nx = cand.iloc[i_next]
        c = cand.c.to_numpy()
        rows.append(dict(time=pd.to_datetime(T, unit="s"), price=base_price, hi=float(p[0]), lo=float(p[1]),
                         trend=float(p[2]), n_high=nx.h, n_low=nx.l, n_close=nx.c, bybit_vol=nx.vol * nx.c,
                         pool_vol=float(pv), pool_L=float(pl), assumed_mult=assumed_mult,
                         ret3=c[i_last] / c[i_last - 3] - 1, ret6=c[i_last] / c[i_last - 6] - 1,
                         dd24=c[i_last] / cand.h.to_numpy()[i_last - 24:i_last + 1].max() - 1))
    return rows, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="default: weights/orca_transformer.pth")
    ap.add_argument("--since", default="2026-11-14 23:00", help="UTC; skips manual install-time snapshots")
    ap.add_argument("--until", default=None, help="UTC upper bound for snapshots, e.g. '2026-11-19 14:40'")
    ap.add_argument("--assumed-multiplier", type=float, default=3.5, help="old-backtest assumption for the comparison row")
    ap.add_argument("--out", default=None, help="optional CSV with per-hour decisions of the model strategy")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = args.weights or os.path.join(ROOT, "weights", "orca_transformer.pth")
    model = OrcaCryptoTransformer(num_features=NUM_FEATURES, seq_len=SEQ_LEN).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()

    snap = load_snapshots(args.since, args.until)
    rows, _ = build_rows(model, device, snap, args.assumed_multiplier)
    if not rows:
        sys.exit("no decision hours: not enough candles or snapshots")

    first, last = rows[0], rows[-1]
    n = len(rows)
    print(f"weights: {os.path.relpath(weights, ROOT)} | decision hours: {n} ({rows[0]['time']} .. {rows[-1]['time']} UTC)")
    print(f"price {first['price']:.2f} -> {last['n_close']:.2f} ({100 * (last['n_close'] / first['price'] - 1):+.1f}%) | "
          f"measured pool volume ${sum(r['pool_vol'] for r in rows) / 1e6:.1f}M vs Bybit ${sum(r['bybit_vol'] for r in rows) / 1e6:.1f}M | "
          f"measured L {np.mean([r['pool_L'] for r in rows]) / 1e6:.1f}M (old backtest: {POOL_ACTIVE_LIQUIDITY / 1e6:.2f}M)")
    trends = np.array([r["trend"] for r in rows])
    print(f"model trend coef: min {trends.min():.4f} median {np.median(trends):.4f} | cash (<{CRITICAL_DROP_THRESHOLD}): "
          f"{(trends < CRITICAL_DROP_THRESHOLD).sum()} h | skew (<{MODERATE_DROP_THRESHOLD}): "
          f"{((trends >= CRITICAL_DROP_THRESHOLD) & (trends < MODERATE_DROP_THRESHOLD)).sum()} h")
    print(f"\nreturns on ${BASE_CAPITAL_USD:.0f}; NET = fees + IL + price-move - costs; benchmarks: hold USDC 0.00%, "
          f"hold SOL {100 * (last['n_close'] / first['price'] - 1):+.2f}%")
    res = {}
    for label, regimes, measured in (("MODEL, measured volume/L", True, True),
                                     ("ALWAYS-LP, measured volume/L", False, True),
                                     (f"MODEL, old assumption x{args.assumed_multiplier:g}", True, False),
                                     (f"ALWAYS-LP, old assumption x{args.assumed_multiplier:g}", False, False)):
        res[label] = run_strategy(rows, regimes, measured)
        summarize(label, res[label])
    if args.out:
        m = res["MODEL, measured volume/L"].merge(pd.DataFrame(rows)[["time", "price", "trend", "pool_vol", "pool_L"]], on="time")
        m.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
