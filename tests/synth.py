"""Synthetic per-second data written in the same store format as data.py."""
import json
import os
from datetime import date, timedelta

import numpy as np
import polars as pl

import config as C
from data import day_start_ms


def rw_seconds(start: date, ndays: int, seed=0, p0=50000.0, sigma=3.0, drop=0.03):
    rng = np.random.default_rng(seed)
    n = ndays * 86400
    base = day_start_ms(start) // 1000
    steps = rng.normal(0, sigma, n)
    c = np.round((p0 + np.cumsum(steps)) / C.TICK) * C.TICK
    o = np.concatenate([[p0], c[:-1]])
    h = np.maximum(o, c) + np.round(np.abs(rng.normal(0, sigma / 2, n)) / C.TICK) * C.TICK
    l = np.minimum(o, c) - np.round(np.abs(rng.normal(0, sigma / 2, n)) / C.TICK) * C.TICK
    bv = rng.lognormal(0, 1, n)
    sv = rng.lognormal(0, 1, n)
    keep = rng.random(n) > drop
    df = pl.DataFrame({"sec": base + np.arange(n), "o": o, "h": h, "l": l, "c": c, "bv": bv, "sv": sv,
                       "n": np.ones(n, np.int32)})
    return df.filter(pl.Series(keep))


def write_store(data_dir, sec: pl.DataFrame):
    os.makedirs(os.path.join(data_dir, "seconds"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "minutes"), exist_ok=True)
    sec = sec.sort("sec").with_columns(pl.col("n").cast(pl.Int32))
    days = (sec["sec"] // 86400).unique().sort().to_list()
    st = {"days": {}, "missing": {}}
    for dn in days:
        d = date(1970, 1, 1) + timedelta(days=int(dn))
        s = sec.filter((pl.col("sec") // 86400) == dn)
        s.write_parquet(os.path.join(data_dir, "seconds", f"{d.isoformat()}.parquet"))
        m = (s.with_columns((pl.col("sec") // 60).alias("minute"),
                            (pl.col("c") / C.TICK).round(0).cast(pl.Int64).alias("ptick"),
                            (pl.col("bv") + pl.col("sv")).alias("vol"))
             .group_by(["minute", "ptick"]).agg(pl.col("vol").sum()).sort(["minute", "ptick"]))
        m.write_parquet(os.path.join(data_dir, "minutes", f"{d.isoformat()}.parquet"))
        st["days"][d.isoformat()] = {"gaps": []}
    with open(os.path.join(data_dir, "status.json"), "w") as f:
        json.dump(st, f)
