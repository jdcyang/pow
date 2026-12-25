#!/usr/bin/env python3 -I
"""Fast hole fill via jiaoch.top tushare-compatible proxy.
Downloads full 1989-2017 daily history for the 45 hole candidates,
applies the same split correction as sp500_sina.py, and rebuilds the
monthly returns matrix (17 sina-complete + 45 proxy-filled)."""
import csv
import json
import os
import re
import time

import requests

PROXY_TOKEN = re.search(r"token=([0-9a-f]+)",
                        open("/home/yang/potf/MCP.txt").read()).group(1)
OUT = "/home/yang/potf/paper_bench/data/sp500_ts"
RAW_SINA = "/home/yang/potf/paper_bench/data/sp500_raw"
OUT_CSV = "/home/yang/potf/paper_bench/data/sp500/sp500_monthly_returns.csv"
MONTHS = [f"{y}-{m:02d}" for y in range(1990, 2018) for m in range(1, 13)]

def fetch(sym):
    path = f"{OUT}/{sym}.csv"
    if os.path.exists(path):
        return "skip"
    r = requests.post("https://jiaoch.top/", json={
        "api_name": "us_daily", "token": PROXY_TOKEN,
        "params": {"ts_code": sym, "start_date": "19890101",
                   "end_date": "20171231"},
        "fields": "trade_date,close,pre_close"}, timeout=120)
    d = r.json()
    if d.get("code") != 0 or not d.get("data") or not d["data"].get("items"):
        return f"err:{d.get('code')}:{str(d.get('msg'))[:40]}"
    rows = d["data"]["items"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "close", "pre_close"])
        w.writerows(rows)
    return "ok"

def ym(d):
    """month key: accepts both ISO (YYYY-MM-DD) and compact (YYYYMMDD)."""
    return d[:7] if "-" in d else f"{d[:4]}-{d[4:6]}"

# Curated split handling.  multiplier convention: pre-split rows are scaled by
# 1/k for a k:1 split and by k for a reverse 1:k split (documented factor).
SPLIT_CANDIDATES = (1.5, 2, 3, 4, 5, 7)
REVERSE_CANDIDATES = (2, 3, 4, 5)
# manual factor overrides {ticker: {yyyymmdd: multiplier_applied_to_pre_rows}}
OVERRIDES = {
    "AIG": {"20090701": 20.0},       # 1:20 reverse split
    "TGT": {"19960718": 31.38/93.25}, # 2:1 split; use actual ratio (source pre-price garbage)
    "AAPL": {"20000621": 0.5},       # 2:1 split (ratio 1.82 due to same-day drop)
}
# events to leave alone (real crashes / spinoffs / crises, NOT splits)
EXCLUDE = {
    ("AAPL", "20000929"),            # profit-warning crash
    ("ABT", "20130102"),             # AbbVie spinoff
    ("BAX", "20150701"),             # Baxalta spinoff
    ("MO", "20080317"),              # PMI spinoff (approx date)
}
def split_correct(rows):
    """rows: sorted (date, close) ascending; returns ym -> adjusted close."""
    if len(rows) < 3:
        return {ym(d): c for d, c in rows}
    tk = getattr(split_correct, "_ticker", "")
    # 1) drop one-day round-trip garbage rows
    keep = [True] * len(rows)
    for i in range(1, len(rows) - 1):
        p, c, n = rows[i - 1][1], rows[i][1], rows[i + 1][1]
        if (c > 0 and abs(c / p - 1) > 0.5 and abs(n / c - 1) > 0.5
                and p > 0 and abs(p / n - 1) < 0.10):
            keep[i] = False
    rows = [r for r, k in zip(rows, keep) if k]
    # 2) find split multipliers
    mult = [1.0] * len(rows)
    for i in range(len(rows) - 1):
        d = rows[i + 1][0]
        if (tk, d) in EXCLUDE:
            continue
        if tk in OVERRIDES and d in OVERRIDES[tk]:
            mult[i + 1] = OVERRIDES[tk][d]
            continue
        r = rows[i][1] / rows[i + 1][1] if rows[i + 1][1] > 0 else 1.0
        for k in SPLIT_CANDIDATES:
            if abs(r - k) / k < 0.06:
                mult[i + 1] = 1.0 / k
                break
        else:
            for k in REVERSE_CANDIDATES:
                if abs(r - 1.0 / k) * k < 0.06:
                    mult[i + 1] = float(k)
                    break
    # 3) apply to pre rows (backward-adjust toward latest scale)
    fprod, acc = [1.0] * len(rows), 1.0
    for i in range(len(rows) - 2, -1, -1):
        if mult[i + 1] != 1.0:
            acc *= mult[i + 1]
        fprod[i] = acc
    closes = {}
    for (d, c), f in zip(rows, fprod):
        closes[ym(d)] = c * f
    return closes

def sina_closes(fn):
    split_correct._ticker = fn[:-5].upper()
    data = json.load(open(f"{RAW_SINA}/{fn}"))
    if not isinstance(data, list):
        return {}
    rows = []
    for d in data:
        try:
            rows.append((d["d"], float(d["c"])))
        except (KeyError, ValueError):
            continue
    rows = [(d, c) for d, c in rows if "1989-01-01" <= d <= "2017-12-31" and c > 0]
    rows.sort()
    return split_correct(rows) if rows else {}

def proxy_closes(sym):
    split_correct._ticker = sym
    path = f"{OUT}/{sym}.csv"
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            d, c, _ = line.strip().split(",")
            rows.append((d, float(c)))
    rows.sort()
    return split_correct(rows)

def main():
    cand = open(f"{OUT}/hole_candidates.txt").read().split()
    sina_full = []
    for fn in sorted(os.listdir(RAW_SINA)):
        closes = sina_closes(fn)
        if closes and all(m in closes for m in MONTHS):
            sina_full.append(fn[:-5])
    print(f"{len(sina_full)} sina-complete tickers")
    universe = {}
    for s in sina_full:
        universe[s] = sina_closes(s + ".json")
    ok = fail = 0
    for i, sym in enumerate(cand):
        r = fetch(sym.upper())
        if r in ("ok", "skip"):
            closes = proxy_closes(sym.upper())
            if all(m in closes for m in MONTHS):
                universe[sym] = closes
                ok += 1
            else:
                print(f"{sym}: coverage incomplete", flush=True)
                fail += 1
        else:
            print(f"{sym}: {r}", flush=True)
            fail += 1
        time.sleep(0.4)
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(cand)} ok={ok} fail={fail}", flush=True)
    names = sorted(universe)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + names)
        for i in range(1, len(MONTHS)):
            m0, m1 = MONTHS[i - 1], MONTHS[i]
            w.writerow([m1.replace("-", "")] + [
                f"{(universe[s][m1] / universe[s][m0] - 1) * 100:.6f}"
                for s in names])
    print(f"UNIVERSE {len(names)} tickers, wrote {OUT_CSV}", flush=True)

if __name__ == "__main__":
    main()
