#!/usr/bin/env python3 -I
"""Comprehensive market data downloader via jiaoch.top proxy.
CN A-shares (daily/weekly/monthly native) + US stocks (daily native,
weekly/monthly aggregated locally).  Resume-safe, adaptive backoff.
Layout: data/market/{cn,us}/{daily,weekly,monthly}/<code>.csv + _meta/
"""
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests

TOKEN = re.search(r"token=([0-9a-f]+)", open("/home/yang/potf/MCP.txt").read()).group(1)
ROOT = "/home/yang/potf/paper_bench/data/market"
HDR = {"User-Agent": "Mozilla/5.0"}
FIELDS_K = "trade_date,open,high,low,close,pre_close,vol,amount"

def call(api, params, fields, tries=4):
    for k in range(tries):
        try:
            r = requests.post("https://jiaoch.top/", json={
                "api_name": api, "token": TOKEN,
                "params": params, "fields": fields}, timeout=90)
            d = r.json()
        except Exception:
            time.sleep(min(300, 10 * (k + 1)))
            continue
        if d.get("code") == 0 and d.get("data") is not None:
            return d["data"].get("items", [])
        if d.get("code") == 40203:
            msg = str(d.get("msg") or "")
            slp = 75 if "分钟" in msg else (620 if "小时" in msg else 1800)
            time.sleep(slp)
            continue
        return None
    return None

def save(path, header, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)

def dl_cn(code):
    out = {}
    for api, freq in [("daily", "daily"), ("weekly", "weekly"),
                      ("monthly", "monthly")]:
        path = f"{ROOT}/cn/{freq}/{code}.csv"
        if os.path.exists(path):
            continue
        rows = call(api, {"ts_code": code, "start_date": "19900101",
                          "end_date": "20261231"}, FIELDS_K)
        if rows is None:
            return f"err {freq}"
        # daily endpoint caps at 6000 rows; fetch second chunk if needed
        if freq == "daily" and len(rows) >= 5999:
            rows2 = call(api, {"ts_code": code, "start_date": "19900101",
                               "end_date": rows[-1][0]}, FIELDS_K)
            if rows2:
                seen = set(r[1] for r in rows)
                rows = [r for r in rows2 if r[1] not in seen] + rows
        rows = sorted(rows, key=lambda r: r[1])
        header = ["code"] + FIELDS_K.split(",")
        save(path, header, [[code] + r for r in rows])
    return None

def dl_us(code):
    path = f"{ROOT}/us/daily/{code}.csv"
    rows = None
    if os.path.exists(path):
        with open(path) as f:
            next(f)
            rows = [r for r in csv.reader(f)]
    else:
        rows = call("us_daily", {"ts_code": code, "start_date": "19890101",
                                 "end_date": "20261231"}, FIELDS_K)
        if rows is None:
            return "err daily"
        rows = sorted(rows, key=lambda r: r[0])
        save(path, ["code"] + FIELDS_K.split(","),
             [[code] + r for r in rows])
    # aggregate weekly (Fri close) and monthly (month-end close)
    for freq in ("weekly", "monthly"):
        p2 = f"{ROOT}/us/{freq}/{code}.csv"
        if os.path.exists(p2):
            continue
        agg = {}
        for r in rows:
            key = r[1][:7] if freq == "monthly" else week_key(r[1])
            agg[key] = r
        save(p2, ["code"] + FIELDS_K.split(","),
             [[code] + agg[k] for k in sorted(agg)])
    return None

def week_key(yyyymmdd):
    import datetime
    dt = datetime.date(int(yyyymmdd[:4]), int(yyyymmdd[4:6]),
                       int(yyyymmdd[6:8]))
    y, w, _ = dt.isocalendar()
    return f"{y}W{w:02d}"

def fetch_lists():
    os.makedirs(f"{ROOT}/_meta", exist_ok=True)
    for api, name, fields in [
            ("stock_basic", "cn_list.csv",
             "ts_code,symbol,name,area,industry,list_date"),
            ("us_basic", "us_list.csv",
             "ts_code,name,enname,classify,list_date")]:
        path = f"{ROOT}/_meta/{name}"
        if os.path.exists(path):
            continue
        rows = call(api, {"exchange": "", "list_status": "L"}
                  if api == "stock_basic" else {"classify": ""}, fields)
        if rows:
            save(path, fields.split(","), rows)

def main():
    fetch_lists()
    cn = [r[0] for r in csv.reader(open(f"{ROOT}/_meta/cn_list.csv"))][1:]
    us = [r[0] for r in csv.reader(open(f"{ROOT}/_meta/us_list.csv"))][1:]
    for d in (f"{ROOT}/cn/daily", f"{ROOT}/cn/weekly", f"{ROOT}/cn/monthly",
              f"{ROOT}/us/daily", f"{ROOT}/us/weekly", f"{ROOT}/us/monthly"):
        os.makedirs(d, exist_ok=True)
    log = open(f"{ROOT}/_meta/download.log", "a", buffering=1)
    t0 = time.time()

    def run(jobs, fn, tag):
        done = err = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(fn, c): c for c in jobs}
            for i, fut in enumerate(futs):
                c = futs[fut]
                try:
                    r = fut.result()
                except Exception as e:
                    r = f"exc {e}"
                if r:
                    err += 1
                    log.write(f"{tag} {c} {r}\n")
                done += 1
                if (i + 1) % 500 == 0:
                    el = time.time() - t0
                    rate = (i + 1) / el * 3600
                    eta = (len(jobs) - i - 1) / ((i + 1) / el) / 3600
                    print(f"{tag} {i+1}/{len(jobs)} err={err} "
                          f"{rate:.0f}/h eta={eta:.1f}h", flush=True)

    print(f"CN: {len(cn)} stocks, US: {len(us)} tickers", flush=True)
    run(cn, dl_cn, "cn")
    run(us, dl_us, "us")
    log.close()
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
