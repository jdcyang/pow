#!/usr/bin/env python3 -I
"""S&P 500 bulk downloader via tushare us_daily (point-tier 5121+).
Serial, adaptive backoff (parses the limit window from error messages),
resume-safe.  Priority: hole candidates (2005-2007 gap) first, then all.

Outputs: data/sp500_ts/<SYM>.csv (date,close,pre_close)
"""
import csv
import json
import os
import re
import time

import requests

TOKEN = open("/home/yang/potf/tushare.txt").read().strip()
CONS = "/tmp/sp500.csv"
OUT = "/home/yang/potf/paper_bench/data/sp500_ts"
HOLE_RANGE = ("20050101", "20070228")
FULL_RANGE = ("19890101", "20171231")

def api_call(sym, rng, fields="ts_code,trade_date,close,pre_close"):
    r = requests.post("http://api.tushare.pro", json={
        "api_name": "us_daily", "token": TOKEN,
        "params": {"ts_code": sym, "start_date": rng[0], "end_date": rng[1]},
        "fields": fields}, timeout=60)
    return r.json()

def backoff(msg):
    if "分钟" in msg:
        return 70
    if "小时" in msg:
        return 620
    if "天" in msg:
        return 8 * 3600
    return 120

def fetch(sym, rng):
    path = f"{OUT}/{sym}_{rng[0]}_{rng[1]}.csv"
    if os.path.exists(path):
        return "skip"
    for k in range(30):
        try:
            d = api_call(sym, rng)
        except Exception as e:
            print(f"  net err {sym}: {e}; sleep 60", flush=True)
            time.sleep(60)
            continue
        code, msg = d.get("code"), str(d.get("msg") or "")
        if code == 0 and d.get("data"):
            rows = d["data"]["items"]
            if not rows:
                return "empty"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["date", "close", "pre_close"])
                w.writerows(rows)
            return "ok"
        if code == 40203:
            s = backoff(msg)
            print(f"  rate limit ({msg[:24]}), sleep {s}s", flush=True)
            time.sleep(s)
            continue
        return f"err:{code}"
    return "fail"

def main():
    os.makedirs(OUT, exist_ok=True)
    tickers = []
    with open(CONS, newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            tickers.append(row["Symbol"])
    # hole candidates first (from sp500_holefill analysis)
    hole_candidates = []
    state = f"{OUT}/hole_candidates.txt"
    if os.path.exists(state):
        hole_candidates = open(state).read().split()
    else:
        hole_candidates = tickers  # fallback: process everything in order
    ok = fail = 0
    for i, sym in enumerate(hole_candidates):
        r = fetch(sym, FULL_RANGE)
        ok += r in ("ok", "skip")
        fail += r == "fail"
        if r not in ("ok", "skip", "empty"):
            print(f"{sym}: {r}", flush=True)
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(hole_candidates)} done (ok={ok}, fail={fail})",
                  flush=True)
        time.sleep(3)  # polite base pace; adaptive backoff handles the rest
    print(f"DONE ok={ok} fail={fail}", flush=True)

if __name__ == "__main__":
    main()
