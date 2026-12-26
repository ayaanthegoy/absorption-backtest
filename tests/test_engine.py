import os
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

import config as C
import engine
import sim
from data import day_start_ms
from tests.synth import rw_seconds, write_store

D0 = date(2026, 3, 1)


def build(tmp, sec, name):
    dd, wd = os.path.join(tmp, name), os.path.join(tmp, name + "_work")
    write_store(dd, sec)
    days = engine.available_days(dd)
    engine.build_features(dd, wd, days, log=lambda *a: None)
    cands = engine.build_candidates(dd, wd, days[1:], log=lambda *a: None)
    return dd, wd, cands


# ---------------------------------------------------------------- HVN levels
def test_hvn_levels_pure():
    C_ = C
    price, atr = 50000.0, 40.0
    pt = np.arange(int(49800 / C_.TICK), int(50200 / C_.TICK))
    vol = np.ones(len(pt))
    px = pt * C_.TICK
    vol += 500 * np.exp(-((px - 49900) / 3) ** 2) + 300 * np.exp(-((px - 50100) / 3) ** 2) \
        + 200 * np.exp(-((px - 50120) / 3) ** 2)        # 50120 is < 1 ATR from 50100: must be dropped
    lv = engine.hvn_levels(0, price, atr, pt, vol)
    peaks = [r["peak"] for r in lv]
    assert abs(peaks[0] - 49900) <= 10 and abs(peaks[1] - 50100) <= 10
    assert all(abs(a - b) >= atr for i, a in enumerate(peaks) for b in peaks[i + 1:])
    assert lv[0]["bucket"] == pytest.approx(10.0)      # 0.02% of 50000
    assert lv[0]["hi"] - lv[0]["lo"] == pytest.approx(0.5 * atr)


def test_hvn_uses_only_past_data(tmp_path):
    sec = rw_seconds(D0, 3, seed=1)
    H = day_start_ms(D0 + timedelta(days=2)) // 1000 + 10 * 3600
    dd, wd = os.path.join(tmp_path, "a"), os.path.join(tmp_path, "a_w")
    write_store(dd, sec)
    engine.build_features(dd, wd, log=lambda *a: None)
    # plant a giant volume node far away, starting exactly at hour H
    far = float(sec["c"].mean()) + 3000
    plant = pl.DataFrame({"sec": np.arange(H, H + 1800), "o": far, "h": far + 0.1, "l": far - 0.1, "c": far,
                          "bv": 1e6, "sv": 1e6, "n": 1}).with_columns(pl.col("n").cast(pl.Int32))
    sec2 = pl.concat([sec.filter((pl.col("sec") < H) | (pl.col("sec") >= H + 1800)), plant]).sort("sec")
    dd2, wd2 = os.path.join(tmp_path, "b"), os.path.join(tmp_path, "b_w")
    write_store(dd2, sec2)
    engine.build_features(dd2, wd2, log=lambda *a: None)
    a = pl.read_parquet(os.path.join(wd, "levels.parquet"))
    b = pl.read_parquet(os.path.join(wd2, "levels.parquet"))
    assert a.filter(pl.col("hour") <= H).equals(b.filter(pl.col("hour") <= H))
    later = b.filter(pl.col("hour") == H + 3600)
    assert (abs(later["peak"] - far) < 20).any()       # the plant shows up only in later hours
    ta = pl.read_parquet(os.path.join(wd, "thresholds.parquet"))
    tb = pl.read_parquet(os.path.join(wd2, "thresholds.parquet"))
    assert ta.filter(pl.col("hour") <= H).equals(tb.filter(pl.col("hour") <= H))


# ---------------------------------------------------------------- no look-ahead
def test_no_lookahead_signals(tmp_path):
    sec = rw_seconds(D0, 3, seed=2, sigma=4.0)
    T = day_start_ms(D0 + timedelta(days=2)) // 1000 + 12 * 3600 + 34 * 60 + 56
    _, _, full = build(tmp_path, sec, "full")
    _, _, cut = build(tmp_path, sec.filter(pl.col("sec") < T), "cut")
    keys = ["kind", "pct", "side", "touch_ts", "sig_ts", "entry_ts", "entry_px", "extreme", "atr", "peak"]
    f = full.filter((pl.col("sig_ts") <= T) & (pl.col("entry_ts") < T)).select(keys).sort(keys)
    c = cut.filter((pl.col("sig_ts") <= T) & (pl.col("entry_ts") < T)).select(keys).sort(keys)
    assert f.height > 50, "test needs signals before T"
    assert f.equals(c)


# ---------------------------------------------------------------- planted absorption
def _ohlc(c):
    o = np.concatenate([[c[0]], c[:-1]])
    return o, np.maximum(o, c) + C.TICK, np.minimum(o, c) - C.TICK


def _ou(n, p, seed, theta=0.002, sigma=1.0):
    rng = np.random.default_rng(seed)
    x = np.empty(n); x[0] = p
    e = rng.normal(0, sigma, n)
    for i in range(1, n):
        x[i] = x[i - 1] + theta * (p - x[i - 1]) + e[i]
    return np.round(x / C.TICK) * C.TICK


def _frame(start_sec, c, bv, sv):
    o, h, l = _ohlc(c)
    return pl.DataFrame({"sec": start_sec + np.arange(len(c)), "o": o, "h": h, "l": l, "c": c,
                         "bv": bv, "sv": sv, "n": np.ones(len(c), np.int32)})


def _planted(tmp_path, sell_per_sec):
    P = 50000.0
    rng = np.random.default_rng(5)
    s0 = day_start_ms(D0) // 1000
    H = s0 + 2 * 86400 + 10 * 3600
    n_hist = H - s0
    base = _frame(s0, _ou(n_hist, P, 9), rng.lognormal(0, 1, n_hist), rng.lognormal(0, 1, n_hist))
    # first pass: find the hour-H level near P
    dd = os.path.join(tmp_path, "pre")
    write_store(dd, base)
    engine.build_features(dd, os.path.join(tmp_path, "pre_w"), log=lambda *a: None)
    lv = pl.read_parquet(os.path.join(tmp_path, "pre_w", "levels.parquet")).filter(pl.col("hour") == H)
    peak = float(lv.sort("vol", descending=True)["peak"][0])
    lo = float(lv.sort("vol", descending=True)["lo"][0])
    # event hour: rally 20 min, fall 20 min into the zone, hover 2 min with heavy selling, drift up
    up = np.linspace(peak, peak + 400, 1200)
    down = np.linspace(peak + 400, peak + 0.5, 1200)
    hover = np.full(120, peak + 1.0)
    rest = np.linspace(peak + 1.0, peak + 60, 3600 - 2520)
    c = np.round(np.concatenate([up, down, hover, rest]) / C.TICK) * C.TICK
    bv = rng.lognormal(0, 1, 3600)
    sv = rng.lognormal(0, 1, 3600)
    sv[2300:3100] = 0.01                 # quiet selling around the touch ...
    sv[2400:2520] = sell_per_sec         # ... except the planted burst (or none)
    ev = _frame(H, c, bv, sv)
    tail = _frame(H + 3600, np.full(7200, peak + 60), rng.lognormal(0, 1, 7200), rng.lognormal(0, 1, 7200))
    sec = pl.concat([base, ev, tail])
    _, _, cands = build(tmp_path, sec, "plant")
    hit = cands.filter((pl.col("kind") == "strategy") & (pl.col("pct") == 95) & (pl.col("side") == 1)
                       & (pl.col("touch_ts") >= H + 2300) & (pl.col("touch_ts") <= H + 2420))
    return hit, H, lo


def test_planted_absorption_detected(tmp_path):
    hit, H, lo = _planted(tmp_path, 50.0)
    assert hit.height == 1
    r = hit.row(0, named=True)
    assert H + 2400 < r["sig_ts"] <= r["touch_ts"] + 600
    assert r["entry_ts"] >= r["sig_ts"] + 1
    assert r["extreme"] >= lo - 1.0


def test_no_absorption_without_heavy_selling(tmp_path):
    hit, _, _ = _planted(tmp_path, 0.01)
    assert hit.height == 0


# ---------------------------------------------------------------- random walk
def test_random_walk_avg_r_near_zero(tmp_path):
    sec = rw_seconds(D0, 6, seed=11, sigma=4.0)
    dd, wd, cands = build(tmp_path, sec, "rw")
    store = sim.SecondStore(dd)
    out = {}
    for kind, cd in (("strategy", True), ("abs_only", False), ("level_only", True)):
        sub = cands.filter(pl.col("kind") == kind)
        if kind != "level_only":
            sub = sub.filter(pl.col("pct") == 95)
        t, _ = sim.run_version(sub, store, 2.0, 0.25, use_cooldown=cd)
        out[kind] = t
    allr = pl.concat([t for t in out.values() if t.height])
    n = allr.height
    m = float(allr["r_a"].mean())
    se = float(allr["r_a"].std()) / np.sqrt(n)
    print({k: (v.height, float(v["r_a"].mean()) if v.height else None) for k, v in out.items()})
    assert n >= 100
    assert abs(m) < max(0.1, 3 * se), (n, m, se)
