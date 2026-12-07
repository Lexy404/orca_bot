"""Hourly read-only snapshots of Orca whirlpools: SOL/USDC -> data/pool_snapshots.csv (legacy format, used by
analyze_pool_volume.py and forward_test.py), extra pools -> data/pool_snapshots_<name>.csv (generic format, see POOLS).

Purpose: build a real history of pool liquidity and fee accrual to replace the backtest's
--volume-multiplier assumption. Only reads public on-chain accounts: no keys, no transactions.

Per snapshot we store raw on-chain values (so nothing is lost) and a liquidity profile:
  - liquidity, sqrt_price, tick, fee_growth_global_a/b (raw integers)
  - profile_L: active liquidity (human sqrt units, same as backtest POOL_ACTIVE_LIQUIDITY) at tick offsets
    PROFILE_OFFSETS around the current tick (1 tick ~ 0.01% price), rebuilt from the neighbouring tick arrays.
Later analysis: the delta of fee_growth_global between two snapshots gives the fees per unit liquidity earned in
between, hence volume = fees / fee_rate (see analysis notes in CLAUDE.md).

Generic format: token A / token B as stored on-chain in the pool (order, mints and decimals read from the chain, not
from the pair name); price = price of token A in token B; vault_a/vault_b = vault balances in token units.
Each pool is snapshotted and retried independently: a failure in one pool never blocks the others.

Usage: python collect_pool_snapshots.py              # one snapshot of every pool (run hourly by launchd / systemd timer)
       python collect_pool_snapshots.py --dry-run    # print the rows, write nothing
       python collect_pool_snapshots.py --only sol_weth [--dry-run]
Env:   ORCA_POOL_ADDRESS (SOL/USDC pool), ORCA_SNAPSHOT_RPC (comma-separated RPC urls)
"""
import base64
import csv
import hashlib
import json
import os
import struct
import sys
import time
from datetime import datetime, timezone

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE_DIR, "data", "pool_snapshots.csv")

POOL = os.environ.get("ORCA_POOL_ADDRESS", "Czfq3xZZDmsdGdUyrNLtRhGc47cXcZtLG4crryfu44zE")
PROGRAM = "whirLbMiicVdio4qvUfM5KAg6Ct8VwpYzGff3uctyCc"
RPCS = [u for u in os.environ.get(
    "ORCA_SNAPSHOT_RPC", "https://api.mainnet-beta.solana.com,https://solana-rpc.publicnode.com"
).split(",") if u]
TICK_ARRAY_SIZE = 88
TICK_BYTES = 113
PROFILE_OFFSETS = [-200, -100, -50, -25, 0, 25, 50, 100, 200]  # ticks from the current tick
RETRY_DELAYS_S = [30, 60, 120, 240]  # SOL/USDC: pauses between whole-snapshot retries (network/DNS outages)
EXTRA_RETRY_DELAYS_S = [30, 90]       # extra pools: shorter, so the whole run stays well inside the hour
PAUSE_BETWEEN_POOLS_S = 3             # be gentle with public RPC rate limits

# Symbols are labels only; order, mints and decimals always come from the chain.
KNOWN_SYMBOLS = {
    "So11111111111111111111111111111111111111112": "SOL",
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",
    "7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs": "whETH",
    "3NZ9JMVBmGAqocybic2c7LQCJScmgsAZ6vQqTDzcqmJh": "WBTC",
    "cbbtcf3aa214zXHbiAZQwf4122FBYbraNdFqgw4iMij": "cbBTC",
}
# name -> (pool address, output file). "sol_usdc" keeps the legacy file name and columns.
POOLS = {
    "sol_usdc": (POOL, os.path.join(BASE_DIR, "data", "pool_snapshots.csv")),
    "sol_weth": ("HktfL7iwGKT5QHjywQkcDnZXScoh811k7akrMZJkCcEF", os.path.join(BASE_DIR, "data", "pool_snapshots_sol_weth.csv")),
    "sol_wbtc": ("B5EwJVDuAauzUEEdwvbuXzbFFgEYnUqqS37TUM1c4PQA", os.path.join(BASE_DIR, "data", "pool_snapshots_sol_wbtc.csv")),
    "cbbtc_usdc": ("HxA6SKW5qA4o12fjVgTpXdq2YnZ5Zv1s7SB4FFomsyLM", os.path.join(BASE_DIR, "data", "pool_snapshots_cbbtc_usdc.csv")),
}
LEGACY = "sol_usdc"

FIELDS = [
    "ts_utc", "slot", "tick_spacing", "fee_rate", "protocol_fee_rate", "tick", "price",
    "liquidity_raw", "sqrt_price_raw", "fee_growth_global_a", "fee_growth_global_b",
    "vault_sol", "vault_usdc", "profile_L",
]  # legacy SOL/USDC file: do not change (analysis scripts depend on it)
GENERIC_FIELDS = [
    "ts_utc", "pool", "symbol_a", "symbol_b", "mint_a", "mint_b", "decimals_a", "decimals_b",
    "slot", "tick_spacing", "fee_rate", "protocol_fee_rate", "tick", "price",
    "liquidity_raw", "sqrt_price_raw", "fee_growth_global_a", "fee_growth_global_b",
    "vault_a", "vault_b", "profile_L",
]

B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
P = 2**255 - 19
D = (-121665 * pow(121666, P - 2, P)) % P


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s:
        n = n * 58 + B58.index(ch)
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return b"\0" * (len(s) - len(s.lstrip("1"))) + raw


def b58encode(b: bytes) -> str:
    n, out = int.from_bytes(b, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = B58[r] + out
    return "1" * (len(b) - len(b.lstrip(b"\0"))) + out


def on_curve(b: bytes) -> bool:
    y = int.from_bytes(b, "little") & ((1 << 255) - 1)
    if y >= P:
        return False
    num, den = (y * y - 1) % P, (D * y * y + 1) % P
    x2 = num * pow(den, P - 2, P) % P
    return x2 == 0 or pow(x2, (P - 1) // 2, P) == 1


def find_pda(seeds: list[bytes], program: str) -> str:
    prog = b58decode(program)
    for bump in range(255, -1, -1):
        h = hashlib.sha256(b"".join(seeds) + bytes([bump]) + prog + b"ProgramDerivedAddress").digest()
        if not on_curve(h):
            return b58encode(h)
    raise RuntimeError("no PDA found")


def rpc(method: str, params: list):
    last = None
    for url in RPCS:
        try:
            r = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=20)
            r.raise_for_status()
            j = r.json()
            if "error" in j:
                raise RuntimeError(j["error"])
            return j["result"]
        except Exception as e:  # noqa: BLE001 - try the next endpoint
            last = e
    raise RuntimeError(f"all RPC endpoints failed: {last}")


def u128(d: bytes, off: int) -> int:
    lo, hi = struct.unpack_from("<QQ", d, off)
    return lo + (hi << 64)


def parse_pool(d: bytes) -> dict:
    return {
        "tick_spacing": struct.unpack_from("<H", d, 41)[0],
        "fee_rate": struct.unpack_from("<H", d, 45)[0],
        "protocol_fee_rate": struct.unpack_from("<H", d, 47)[0],
        "liquidity": u128(d, 49),
        "mint_a": b58encode(d[101:133]),
        "mint_b": b58encode(d[181:213]),
        "sqrt_price": u128(d, 65),
        "tick": struct.unpack_from("<i", d, 81)[0],
        "vault_a": b58encode(d[133:165]),
        "fee_growth_a": u128(d, 165),
        "vault_b": b58encode(d[213:245]),
        "fee_growth_b": u128(d, 245),
    }


FIXED_TICK_ARRAY = hashlib.sha256(b"account:TickArray").digest()[:8]          # 88 ticks x 113 bytes
DYNAMIC_TICK_ARRAY = hashlib.sha256(b"account:DynamicTickArray").digest()[:8]  # only initialized ticks stored
DYN_TICK_DATA = 112  # liquidity_net i128, liquidity_gross u128, fee_growth_outside_a/b u128, 3 reward growths u128


def parse_tick_array(d: bytes, spacing: int) -> dict[int, int]:
    """{tick_index: liquidity_net} for the initialized ticks of one tick array account (fixed or dynamic layout)."""
    start = struct.unpack_from("<i", d, 8)[0]
    out = {}
    if d[:8] == FIXED_TICK_ARRAY:
        for i in range(TICK_ARRAY_SIZE):
            off = 12 + i * TICK_BYTES
            if d[off] == 1:
                lo, hi = struct.unpack_from("<Qq", d, off + 1)  # liquidity_net is i128
                out[start + i * spacing] = lo + (hi << 64)
    elif d[:8] == DYNAMIC_TICK_ARRAY:
        # 8 disc | 4 start | 32 whirlpool | 16 tick_bitmap | per tick: 1 tag byte, + 112 data bytes if initialized
        bitmap = int.from_bytes(d[44:60], "little")
        off = 60
        for i in range(TICK_ARRAY_SIZE):
            tag = d[off]
            if tag != ((bitmap >> i) & 1):
                raise RuntimeError(f"dynamic tick array: tag/bitmap mismatch at tick {i}")
            off += 1
            if tag:
                lo, hi = struct.unpack_from("<Qq", d, off)
                out[start + i * spacing] = lo + (hi << 64)
                off += DYN_TICK_DATA
        if off != len(d):
            raise RuntimeError(f"dynamic tick array: parsed {off} of {len(d)} bytes")
    else:
        raise RuntimeError(f"unknown tick array discriminator {d[:8].hex()}")
    return out


def tick_array_start(tick: int, spacing: int) -> int:
    span = spacing * TICK_ARRAY_SIZE
    return (tick // span) * span  # floor division: correct for negative ticks


def mint_decimals(mint: str) -> int:
    """Decimals of an SPL / Token-2022 mint (byte 44 of the mint account)."""
    acc = rpc("getAccountInfo", [mint, {"encoding": "base64"}])["value"]
    if not acc:
        raise RuntimeError(f"mint {mint} not found")
    return base64.b64decode(acc["data"][0])[44]


def liquidity_profile(pool: dict, address: str, l_scale: float) -> dict[int, float]:
    """Active liquidity (human units) at PROFILE_OFFSETS ticks around the current tick."""
    spacing, tick = pool["tick_spacing"], pool["tick"]
    span = spacing * TICK_ARRAY_SIZE
    base = tick_array_start(tick, spacing)
    nets: dict[int, int] = {}
    for k in (-1, 0, 1):
        pda = find_pda([b"tick_array", b58decode(address), str(base + k * span).encode()], PROGRAM)
        acc = rpc("getAccountInfo", [pda, {"encoding": "base64"}])["value"]
        if acc:  # a neighbouring uninitialized tick array simply has no liquidity changes
            nets.update(parse_tick_array(base64.b64decode(acc["data"][0]), spacing))
        elif k == 0:  # the array holding the current tick must exist; otherwise the PDA derivation is wrong
            raise RuntimeError(f"current tick array {pda} (start {base}) not found")

    ticks = sorted(nets)
    profile = {}
    for off in PROFILE_OFFSETS:
        target = tick + off
        liq = pool["liquidity"]
        if target >= tick:   # crossing initialized ticks upwards adds their net liquidity
            liq += sum(nets[t] for t in ticks if tick < t <= target)
        else:                # crossing downwards removes it (a tick at `tick` itself is already below price)
            liq -= sum(nets[t] for t in ticks if target < t <= tick)
        profile[off] = max(liq, 0) / l_scale
    return profile


def snapshot(address: str, legacy: bool) -> dict:
    res = rpc("getAccountInfo", [address, {"encoding": "base64"}])
    d = base64.b64decode(res["value"]["data"][0])
    if len(d) < 261 or res["value"]["owner"] != PROGRAM:
        raise RuntimeError("unexpected pool account (wrong owner or layout)")
    pool = parse_pool(d)
    dec_a, dec_b = mint_decimals(pool["mint_a"]), mint_decimals(pool["mint_b"])
    price = (pool["sqrt_price"] / 2**64) ** 2 * 10 ** (dec_a - dec_b)  # token A priced in token B
    l_scale = 10 ** ((dec_a + dec_b) / 2)  # raw liquidity -> human sqrt units
    vault_a = float(rpc("getTokenAccountBalance", [pool["vault_a"]])["value"]["uiAmount"])
    vault_b = float(rpc("getTokenAccountBalance", [pool["vault_b"]])["value"]["uiAmount"])
    profile = liquidity_profile(pool, address, l_scale)
    common = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "slot": res["context"]["slot"],
        "tick_spacing": pool["tick_spacing"],
        "fee_rate": pool["fee_rate"],
        "protocol_fee_rate": pool["protocol_fee_rate"],
        "tick": pool["tick"],
        "liquidity_raw": pool["liquidity"],
        "sqrt_price_raw": pool["sqrt_price"],
        "fee_growth_global_a": pool["fee_growth_a"],
        "fee_growth_global_b": pool["fee_growth_b"],
        "profile_L": json.dumps({str(k): round(v, 1) for k, v in profile.items()}),
    }
    if legacy:  # exact legacy row: SOL/USDC only, guarded so a wrong pool can never land in that file
        if (pool["mint_a"], pool["mint_b"]) != ("So11111111111111111111111111111111111111112",
                                                "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"):
            raise RuntimeError("legacy file expects the SOL/USDC pool")
        return {**common, "price": round(price, 6), "vault_sol": vault_a, "vault_usdc": vault_b}
    return {
        **common,
        "pool": address,
        "symbol_a": KNOWN_SYMBOLS.get(pool["mint_a"], pool["mint_a"][:6]),
        "symbol_b": KNOWN_SYMBOLS.get(pool["mint_b"], pool["mint_b"][:6]),
        "mint_a": pool["mint_a"], "mint_b": pool["mint_b"],
        "decimals_a": dec_a, "decimals_b": dec_b,
        "price": f"{price:.10g}",  # significant digits: SOL/WBTC is ~0.0013
        "vault_a": vault_a, "vault_b": vault_b,
    }


def snapshot_with_retries(name: str, address: str, legacy: bool) -> dict | None:
    """Retry the whole snapshot (all RPC reads together, so the row is consistent); None after the last failure."""
    delays = RETRY_DELAYS_S if legacy else EXTRA_RETRY_DELAYS_S
    for attempt, delay in enumerate([*delays, None], start=1):
        try:
            return snapshot(address, legacy)
        except Exception as e:  # noqa: BLE001
            ts = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}"
            if delay is None:
                print(f"[{ts}] {name}: snapshot failed (attempt {attempt}, giving up): {type(e).__name__}: {e}", file=sys.stderr)
                return None
            print(f"[{ts}] {name}: snapshot failed (attempt {attempt}, retry in {delay}s): {type(e).__name__}: {e}", file=sys.stderr)
            time.sleep(delay)
    return None


def append_row(path: str, fields: list[str], row: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow(row)


def main(argv: list[str]) -> int:
    dry = "--dry-run" in argv
    names = list(POOLS)
    if "--only" in argv:
        names = [argv[argv.index("--only") + 1]]
        if names[0] not in POOLS:
            print(f"unknown pool {names[0]!r}; known: {', '.join(POOLS)}", file=sys.stderr)
            return 2
    failed = 0
    for i, name in enumerate(names):  # SOL/USDC first, so its timestamps stay on the usual grid
        if i:
            time.sleep(PAUSE_BETWEEN_POOLS_S)
        address, out = POOLS[name]
        legacy = name == LEGACY
        row = snapshot_with_retries(name, address, legacy)
        if row is None:
            failed += 1
            continue
        if dry:
            print(f"[dry-run] {name} -> {os.path.relpath(out, BASE_DIR)}: {json.dumps(row)}")
            continue
        append_row(out, FIELDS if legacy else GENERIC_FIELDS, row)
        pair = "SOL/USDC" if legacy else f"{row['symbol_a']}/{row['symbol_b']}"
        print(f"[{row['ts_utc']}] {name}: saved snapshot {pair}: tick={row['tick']} price={row['price']} L_raw={row['liquidity_raw']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
