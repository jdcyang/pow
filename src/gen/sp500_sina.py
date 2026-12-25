#!/usr/bin/env python3 -I
"""Download S&P 500 daily prices from sina US API, split-correct, and
emit a Fama-French-format monthly returns matrix.
Splits are neutralized by rescaling the price history at integer-ratio
breaks; dividends are NOT adjusted (price returns, disclosed)."""
import csv
import json
import os
import time

import requests

CONS = "/tmp/sp500.csv"
RAW = "/home/yang/potf/paper_bench/data/sp500_raw"
OUT = "/home/yang/potf/paper_bench/data/sp500"
BEG, END = "1989-01-01", "2017-12-31"

HDR = {"User-Agent": "Mozilla/5.0"}

def fetch_daily(sym):
    path = f"{RAW}/{sym}.json"
    if os.path.exists(path):
        return json.load(open(path))
    url = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/"
           f"var%20t=/US_MinKService.getDailyK?symbol={sym}&___qn=3")
    for k in range(5):
        try:
            r = requests.get(url, headers=HDR, timeout=40)
            t = r.text
            if "([" in t:
                data = json.loads(t[t.find("([") + 1: t.rfind(")")])
                with open(path, "w") as f:
                    json.dump(data, f)
                return data
        except Exception:
            pass
        time.sleep(min(60, 2 ** k * 2))
    return None

def to_monthly_closes(data):
    if not isinstance(data, list):
        return {}
    rows = []
    for d in data:
        try:
            rows.append((d["d"], float(d["c"])))
        except (KeyError, ValueError):
            continue
    rows = [(d, c) for d, c in rows if BEG <= d <= END and c > 0]
    rows.sort()
    if not rows:
        return {}
    # rebuild adjusted series
    adj = []
    ratio_acc = 1.0
    factors = []
    for i in range(len(rows) - 2, -1, -1):
        d0, c0 = rows[i]
        d1, c1 = rows[i + 1]
        factor = 1.0
        ratio = c0 / c1
        for cand in (2, 3, 4, 5, 6, 7, 8, 10, 12, 20):
            if abs(ratio - cand) / cand < 0.06:
                factor = cand
                break
        factors.append((i + 1, factor))
    # adjusted price for row i: c_i * prod(factors after i)
    fprod = [1.0] * len(rows)
    acc = 1.0
    pos = {idx: f for idx, f in factors}
    for i in range(len(rows) - 1, -1, -1):
        if i + 1 in pos:
            acc *= pos[i + 1]
        fprod[i] = acc
    closes = {}
    for (d, c), f in zip(rows, fprod):
        ym = d[:7]
        closes[ym] = c * f  # last row of each month (sorted) overwrites
    return closes
def main():
    tickers = []
    with open(CONS, newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            tickers.append(row["Symbol"].lower().replace("-", "."))
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    series = {}
    for i, sym in enumerate(tickers):
        data = fetch_daily(sym)
        if data:
            closes = to_monthly_closes(data)
            if len(closes) >= 336:
                series[sym] = closes
        if (i + 1) % 25 == 0:
            print(f"{i+1}/{len(tickers)}: {len(series)} usable", flush=True)
        time.sleep(0.8)
    # require full 1990-01..2017-12 coverage
    months = sorted(set().union(*[set(v) for v in series.values()]))
    months = [m for m in months if "1990-01" <= m <= "2017-12"]
    keep = {s: v for s, v in series.items()
            if all(m in v for m in months)}
    print(f"{len(keep)} tickers with full coverage of {len(months)} months")
    # returns matrix (decimal), FF format: date, r1, r2, ... (percent)
    names = sorted(keep)
    with open(f"{OUT}/sp500_monthly_returns.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + names)
        for i in range(1, len(months)):
            m0, m1 = months[i - 1], months[i]
            row = [m1.replace("-", "")]
            for s in names:
                row.append(f"{(keep[s][m1] / keep[s][m0] - 1) * 100:.6f}")
            w.writerow(row)
    print("wrote", f"{OUT}/sp500_monthly_returns.csv")

if __name__ == "__main__":
    main()
