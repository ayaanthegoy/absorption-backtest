"""Download Binance USD-M futures aggTrades one day at a time and store compact Parquet.

For each day:
  1. download the zip (resumable) and its .CHECKSUM, verify SHA256
  2. parse (with or without header row; ms or us timestamps)
  3. write seconds/<day>.parquet  : per-second OHLC, aggressive buy / sell volume, trade count
     write minutes/<day>.parquet  : volume per minute per price tick (exact, re-bucketed later)
  4. re-read both files and check them against the raw totals
  5. delete the raw zip, record the day in status.json

Missing days and intra-day gaps are recorded, never filled. All times are UTC.

Usage (PowerShell, venv active):
  python data.py download                      # full study period from config.py
  python data.py download --start 2026-12-20 --end 2026-12-22 --data data_trial
  python data.py estimate --data data_trial    # size / time estimate for the full period
  python data.py report                        # missing days and gaps
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime, timedelta, timezone

import polars as pl

import config as C

UA = {"User-Agent": "research-backtest/1.0"}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def day_range(start: date, end: date):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def full_period():
    return C.STUDY_START - timedelta(days=C.WARMUP_DAYS), C.STUDY_END


def url_for(day: date) -> str:
    return f"{C.BASE_URL}/{C.SYMBOL}/{C.SYMBOL}-aggTrades-{day.isoformat()}.zip"


def day_start_ms(day: date) -> int:
    return int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp() * 1000)


def seconds_path(data_dir, day):
    return os.path.join(data_dir, "seconds", f"{day.isoformat()}.parquet")


def minutes_path(data_dir, day):
    return os.path.join(data_dir, "minutes", f"{day.isoformat()}.parquet")


def load_status(data_dir):
    p = os.path.join(data_dir, "status.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {"days": {}, "missing": {}}


def save_status(data_dir, st):
    p = os.path.join(data_dir, "status.json")
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


# ----------------------------------------------------------------------------
# parsing (unit-tested)
# ----------------------------------------------------------------------------
COLS = ["agg_trade_id", "price", "quantity", "first_trade_id", "last_trade_id", "transact_time", "is_buyer_maker"]


def parse_aggtrades_csv(raw: bytes):
    """Return (DataFrame[agg_trade_id, price, qty, ts_ms, is_buyer_maker], info).

    Handles files with or without a header row, and timestamps in ms or us.
    """
    first = raw[: raw.find(b"\n")].strip()
    has_header = not first[:1].isdigit()
    df = pl.read_csv(
        io.BytesIO(raw),
        has_header=has_header,
        new_columns=COLS,
        schema_overrides={"price": pl.Float64, "quantity": pl.Float64,
                          "transact_time": pl.Int64, "agg_trade_id": pl.Int64,
                          "first_trade_id": pl.Int64, "last_trade_id": pl.Int64,
                          "is_buyer_maker": pl.String},
    )
    mx = int(df["transact_time"].max())
    if mx >= 10 ** 17:
        raise ValueError("timestamps look like nanoseconds; not handled")
    unit = "us" if mx >= 10 ** 15 else "ms"
    ts = pl.col("transact_time") // 1000 if unit == "us" else pl.col("transact_time")
    df = df.select(
        pl.col("agg_trade_id"),
        pl.col("price"),
        pl.col("quantity").alias("qty"),
        ts.alias("ts_ms"),
        (pl.col("is_buyer_maker").str.to_lowercase() == "true").alias("is_buyer_maker"),
    ).sort("agg_trade_id")
    return df, {"has_header": has_header, "ts_unit": unit, "rows": df.height}


def aggressor_exprs():
    """is_buyer_maker = True means the BUYER was the maker, so the SELLER was the aggressor."""
    buy = pl.when(~pl.col("is_buyer_maker")).then(pl.col("qty")).otherwise(0.0)
    sell = pl.when(pl.col("is_buyer_maker")).then(pl.col("qty")).otherwise(0.0)
    return buy, sell


def aggregate(df: pl.DataFrame):
    buy, sell = aggressor_exprs()
    sec = (
        df.with_columns((pl.col("ts_ms") // 1000).alias("sec"), buy.alias("bq"), sell.alias("sq"))
        .group_by("sec", maintain_order=True)
        .agg(
            pl.col("price").first().alias("o"),
            pl.col("price").max().alias("h"),
            pl.col("price").min().alias("l"),
            pl.col("price").last().alias("c"),
            pl.col("bq").sum().alias("bv"),
            pl.col("sq").sum().alias("sv"),
            pl.len().cast(pl.Int32).alias("n"),
        )
        .sort("sec")
    )
    mins = (
        df.with_columns(
            (pl.col("ts_ms") // 60000).alias("minute"),
            (pl.col("price") / C.TICK).round(0).cast(pl.Int64).alias("ptick"),
        )
        .group_by(["minute", "ptick"])
        .agg(pl.col("qty").sum().alias("vol"))
        .sort(["minute", "ptick"])
    )
    return sec, mins


def find_gaps(secs, day: date, min_gap=C.GAP_REPORT_SECONDS):
    """Gaps (no trades) longer than min_gap seconds, including at the day edges."""
    s0 = day_start_ms(day) // 1000
    pts = [s0 - 1] + list(secs) + [s0 + 86400]
    gaps = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a - 1 >= min_gap:
            gaps.append([int(a + 1), int(b - 1), int(b - a - 1)])
    return gaps


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------
def http_get(url, dest=None, resume=True, retries=4):
    for attempt in range(retries):
        try:
            headers = dict(UA)
            mode = "wb"
            if dest and resume and os.path.exists(dest):
                headers["Range"] = f"bytes={os.path.getsize(dest)}-"
                mode = "ab"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                if dest is None:
                    return r.read()
                if mode == "ab" and r.status != 206:
                    mode = "wb"          # server ignored Range: start again
                with open(dest, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                return dest
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if e.code == 416:            # already complete
                return dest
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {err}")


def head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def process_day(day: date, data_dir: str, st: dict):
    key = day.isoformat()
    if key in st["days"] and os.path.exists(seconds_path(data_dir, day)) and os.path.exists(minutes_path(data_dir, day)):
        return "skip"
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(os.path.join(data_dir, "seconds"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "minutes"), exist_ok=True)
    url = url_for(day)
    zpath = os.path.join(raw_dir, os.path.basename(url))
    t0 = time.time()
    try:
        expected = http_get(url + ".CHECKSUM").decode().split()[0].strip().lower()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            st["missing"][key] = "not published (404)"
            return "missing"
        raise
    http_get(url, zpath + ".part")
    got = sha256_file(zpath + ".part")
    if got != expected:
        os.remove(zpath + ".part")      # corrupt: start fresh next time
        http_get(url, zpath + ".part", resume=False)
        got = sha256_file(zpath + ".part")
        if got != expected:
            st["missing"][key] = "checksum mismatch after re-download"
            os.remove(zpath + ".part")
            return "missing"
    os.replace(zpath + ".part", zpath)
    zip_bytes = os.path.getsize(zpath)
    t_dl = time.time() - t0

    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        raw = z.read(name)
    df, info = parse_aggtrades_csv(raw)
    del raw
    lo, hi = day_start_ms(day), day_start_ms(day) + 86400000
    outside = df.filter((pl.col("ts_ms") < lo) | (pl.col("ts_ms") >= hi)).height
    df = df.filter((pl.col("ts_ms") >= lo) & (pl.col("ts_ms") < hi))
    sec, mins = aggregate(df)

    sp, mp = seconds_path(data_dir, day), minutes_path(data_dir, day)
    sec.write_parquet(sp + ".tmp", compression="zstd")
    mins.write_parquet(mp + ".tmp", compression="zstd")
    # verify by re-reading
    s2, m2 = pl.read_parquet(sp + ".tmp"), pl.read_parquet(mp + ".tmp")
    tot_qty = float(df["qty"].sum())
    ok = (
        s2.height == sec.height
        and int(s2["n"].sum()) == df.height
        and abs(float(s2["bv"].sum() + s2["sv"].sum()) - tot_qty) <= 1e-6 * max(1.0, tot_qty)
        and abs(float(m2["vol"].sum()) - tot_qty) <= 1e-6 * max(1.0, tot_qty)
    )
    if not ok:
        raise RuntimeError(f"{key}: parquet verification failed, raw kept at {zpath}")
    os.replace(sp + ".tmp", sp)
    os.replace(mp + ".tmp", mp)
    os.remove(zpath)

    st["days"][key] = {
        "rows": info["rows"], "has_header": info["has_header"], "ts_unit": info["ts_unit"],
        "rows_outside_day": outside, "seconds": sec.height, "zip_bytes": zip_bytes,
        "parquet_bytes": os.path.getsize(sp) + os.path.getsize(mp),
        "download_s": round(t_dl, 2), "process_s": round(time.time() - t0 - t_dl, 2),
        "gaps": find_gaps(sec["sec"].to_list(), day),
    }
    st["missing"].pop(key, None)
    return "ok"


def cmd_download(args):
    start = date.fromisoformat(args.start) if args.start else full_period()[0]
    end = date.fromisoformat(args.end) if args.end else full_period()[1]
    st = load_status(args.data)
    days = list(day_range(start, end))
    print(f"Downloading {len(days)} days {start} .. {end} into {args.data}/", flush=True)
    t0 = time.time()
    for i, d in enumerate(days, 1):
        r = process_day(d, args.data, st)
        save_status(args.data, st)
        el = time.time() - t0
        info = st["days"].get(d.isoformat(), {})
        print(f"[{i}/{len(days)}] {d} {r:7s} rows={info.get('rows', '-')} "
              f"elapsed={el/60:.1f} min", flush=True)
    print_report(args.data, start, end)


def print_report(data_dir, start=None, end=None):
    st = load_status(data_dir)
    if start is None:
        start, end = full_period()
    days = [d.isoformat() for d in day_range(start, end)]
    missing = [d for d in days if d not in st["days"]]
    print(f"Days present: {len(days) - len(missing)}/{len(days)}")
    for d in missing:
        print(f"  MISSING {d}: {st['missing'].get(d, 'not downloaded yet')}")
    ng = 0
    for d in days:
        for a, b, n in st["days"].get(d, {}).get("gaps", []):
            ng += 1
            print(f"  GAP {datetime.fromtimestamp(a, timezone.utc):%Y-%m-%d %H:%M:%S} .. "
                  f"{datetime.fromtimestamp(b, timezone.utc):%H:%M:%S} UTC ({n} s without trades)")
    print(f"Gaps longer than {C.GAP_REPORT_SECONDS}s: {ng}")


def cmd_estimate(args):
    st = load_status(args.data)
    done = list(st["days"].values())
    if not done:
        sys.exit("run a trial download first")
    start, end = full_period()
    days = list(day_range(start, end))
    print(f"Checking published sizes for {len(days)} days (HEAD requests)...", flush=True)
    total, missing = 0, []
    for i, d in enumerate(days, 1):
        s = head_size(url_for(d))
        if s is None:
            missing.append(d.isoformat())
        else:
            total += s
        if i % 50 == 0:
            print(f"  {i}/{len(days)}", flush=True)
    zip_sum = sum(x["zip_bytes"] for x in done)
    pq_sum = sum(x["parquet_bytes"] for x in done)
    dl_s = sum(x["download_s"] for x in done)
    pr_s = sum(x["process_s"] for x in done)
    ratio = pq_sum / zip_sum
    n = len(days) - len(missing)
    est = {
        "days": n, "missing_days": missing,
        "download_GB": round(total / 1e9, 2),
        "parquet_GB_est": round(total * ratio / 1e9, 2),
        "peak_extra_disk_GB": round(max(x["zip_bytes"] for x in done) * 6 / 1e9, 2),
        "download_hours_est": round(total / zip_sum * dl_s / 3600, 2),
        "process_hours_est": round(total / zip_sum * pr_s / 3600, 2),
    }
    print(json.dumps(est, indent=1))
    with open(os.path.join(args.data, "estimate.json"), "w") as f:
        json.dump(est, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("download", "estimate", "report"):
        p = sub.add_parser(name)
        p.add_argument("--data", default=C.DATA_DIR)
        p.add_argument("--start")
        p.add_argument("--end")
    args = ap.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "estimate":
        cmd_estimate(args)
    else:
        s = date.fromisoformat(args.start) if args.start else None
        e = date.fromisoformat(args.end) if args.end else None
        print_report(args.data, s, e)


if __name__ == "__main__":
    main()
