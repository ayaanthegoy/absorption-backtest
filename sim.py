"""Trade simulation on 1-second data, costs, controls and statistics.

Fill rules (from the brief):
* Entry: market, at the first trade price >= 1 s after the signal bar closes (open of that second).
* Stop: fills at the WORSE of the stop price and that second's worst price (low for a long,
  high for a short). If a second touches the stop at all, its worst price is at or beyond the
  stop, so the stop always fills at that second's extreme. This is deliberately pessimistic.
* Target: needs price to trade at least 1 tick beyond it, and fills at the target.
* Stop and target hit in the same second counts as a stop.
* Time exit after 60 minutes: the first trade at or after entry + 3600 s.

REPORT-ONLY "soft" stop fill (added at the user's request; never used for selection, pass
rules or the verdict): the stop fills at the stop price, or at the second's open if that
second opened beyond the stop. Exit timing is identical, so the trade list is identical;
only the fill price of stop exits changes (column exit_px_soft, net R columns r_soft_*).
"""
import os
from collections import OrderedDict
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl

import config as C
from engine import DAY, load_dense


# ----------------------------------------------------------------------------
# per-second store with a small cache
# ----------------------------------------------------------------------------
class SecondStore:
    def __init__(self, data_dir, cache_days=4):
        self.data_dir = data_dir
        self.cache = OrderedDict()
        self.cache_days = cache_days

    def window(self, start_ts, n):
        """Dense arrays (o, h, l, c, present) for seconds [start_ts, start_ts + n)."""
        d0 = datetime.fromtimestamp(start_ts, timezone.utc).date()
        nd = (start_ts + n - 1) // DAY - start_ts // DAY + 1
        parts = []
        for k in range(nd):
            parts.append(self._day(d0 + timedelta(days=k)))
        o = np.concatenate([p.o for p in parts])
        h = np.concatenate([p.h for p in parts])
        l = np.concatenate([p.l for p in parts])
        c = np.concatenate([p.c for p in parts])
        pr = np.concatenate([p.present for p in parts])
        off = start_ts - parts[0].base
        sl = slice(off, off + n)
        return o[sl], h[sl], l[sl], c[sl], pr[sl]

    def _day(self, d):
        if d in self.cache:
            self.cache.move_to_end(d)
            return self.cache[d]
        dd = load_dense(self.data_dir, d, 1)
        self.cache[d] = dd
        if len(self.cache) > self.cache_days:
            self.cache.popitem(last=False)
        return dd


# ----------------------------------------------------------------------------
# exit simulation (unit-tested)
# ----------------------------------------------------------------------------
def simulate_exit(o, h, l, pr, side, stop, target, tick=C.TICK, max_s=C.TIME_EXIT_S):
    """Arrays start at the entry second (index 0). Returns (exit_offset_s, exit_price, reason)."""
    H, L = h[:max_s], l[:max_s]
    with np.errstate(invalid="ignore"):
        if side == 1:
            stop_hit = L <= stop
            tgt_hit = H >= target + tick - 1e-9
        else:
            stop_hit = H >= stop
            tgt_hit = L <= target - tick + 1e-9
    any_hit = stop_hit | tgt_hit
    if any_hit.any():
        i = int(np.argmax(any_hit))
        if stop_hit[i]:                       # includes "both in the same second"
            px = min(stop, L[i]) if side == 1 else max(stop, H[i])
            return i, float(px), "stop"
        return i, float(target), "target"
    j = np.flatnonzero(pr[max_s:])
    if len(j):
        k = max_s + int(j[0])
        return k, float(o[k]), "time"
    pj = np.flatnonzero(pr[:max_s])            # no trade after the hour in the loaded data
    k = int(pj[-1]) if len(pj) else 0
    return k, float(o[k]), "time_nodata"


def soft_stop_px(open_px, stop, side):
    """Report-only soft stop fill: the stop price, or the open if the second opened beyond it."""
    return float(min(stop, open_px)) if side == 1 else float(max(stop, open_px))


def round_tick(x, tick=C.TICK):
    return round(x / tick) * tick


def costs_px(entry, exitp, level):
    cfg = C.COSTS[level]
    return cfg["fee"] * (entry + exitp) + 2 * cfg["slip_ticks"] * C.TICK


def add_costs(df: pl.DataFrame) -> pl.DataFrame:
    """Adds r_a, r_b, r_c (net R) and cost_r_* columns; r_soft_* too if exit_px_soft exists (report only)."""
    cols = []
    for lv, cfg in C.COSTS.items():
        cost = cfg["fee"] * (pl.col("entry_px") + pl.col("exit_px")) + 2 * cfg["slip_ticks"] * C.TICK
        cols.append((cost / pl.col("risk")).alias(f"cost_r_{lv}"))
        cols.append(((pl.col("pnl_px") - cost) / pl.col("risk")).alias(f"r_{lv}"))
        if "exit_px_soft" in df.columns:
            cost_s = cfg["fee"] * (pl.col("entry_px") + pl.col("exit_px_soft")) + 2 * cfg["slip_ticks"] * C.TICK
            pnl_s = pl.col("side") * (pl.col("exit_px_soft") - pl.col("entry_px"))
            cols.append(((pnl_s - cost_s) / pl.col("risk")).alias(f"r_soft_{lv}"))
    return df.with_columns(cols)


# ----------------------------------------------------------------------------
# run one version over a candidate set
# ----------------------------------------------------------------------------
def run_version(cands: pl.DataFrame, store: SecondStore, target_r, stop_buffer_atr, use_cooldown=True,
                reverse=False):
    """Sequential: one position at a time; a traded level is unusable for LEVEL_COOLDOWN_S after the exit.
    Returns (trades DataFrame, funnel dict)."""
    cands = cands.sort(["entry_ts", "sig_ts"])
    busy_until = -1
    cool = []                                      # (peak, half_width, until_ts)
    trades = []
    f = {"candidates": cands.height, "entry_beyond_stop": 0, "position_open": 0, "level_cooldown": 0}
    for r in cands.iter_rows(named=True):
        side = r["side"]
        stop = round_tick(r["extreme"] - side * stop_buffer_atr * r["atr"])
        entry = r["entry_px"]
        risk = side * (entry - stop)
        if risk <= 0:
            f["entry_beyond_stop"] += 1
            continue
        if r["entry_ts"] <= busy_until:
            f["position_open"] += 1
            continue
        if use_cooldown and np.isfinite(r["peak"]):
            cool = [c for c in cool if c[2] > r["entry_ts"]]
            if any(abs(r["peak"] - p) <= hw for p, hw, _ in cool):
                f["level_cooldown"] += 1
                continue
        tr = _trade(r, store, side, entry, stop, risk, target_r)
        trades.append(tr)
        busy_until = tr["exit_ts"]
        if use_cooldown and np.isfinite(r["peak"]):
            cool.append((r["peak"], r["level_hw"], tr["exit_ts"] + C.LEVEL_COOLDOWN_S))
    f["trades"] = len(trades)
    df = trades_frame(trades)
    return df, f


def _trade(r, store, side, entry, stop, risk, target_r):
    target = round_tick(entry + side * target_r * risk)
    o, h, l, c, pr = store.window(r["entry_ts"], C.TIME_EXIT_S + 1800)
    off, px, reason = simulate_exit(o, h, l, pr, side, stop, target)
    px_soft = soft_stop_px(o[off], stop, side) if reason == "stop" else px
    out = dict(r)
    out.update({"stop": stop, "target": target, "risk": risk, "risk_atr": risk / r["atr"],
                "exit_ts": r["entry_ts"] + off, "exit_px": px, "exit_px_soft": px_soft, "reason": reason,
                "pnl_px": side * (px - entry), "target_r": target_r})
    return out


def reverse_trades(trades: pl.DataFrame, store: SecondStore, target_r):
    """The same accepted signals traded the other way: same entry, same risk, stop and
    target mirrored (stop = entry + risk for a reversed long, target = entry - target_r * risk)."""
    out = []
    for r in trades.iter_rows(named=True):
        side = -r["side"]
        entry, risk = r["entry_px"], r["risk"]
        stop = round_tick(entry - side * risk)
        rr = dict(r)
        rr["side"] = side
        out.append(_trade(rr, store, side, entry, stop, side * (entry - stop), target_r))
    return trades_frame(out)


TRADE_COLS = ["kind", "pct", "side", "touch_ts", "sig_ts", "entry_ts", "entry_px", "extreme", "atr", "peak",
              "zone_lo", "zone_hi", "level_hw", "stop", "target", "risk", "risk_atr", "exit_ts", "exit_px",
              "exit_px_soft", "reason", "pnl_px", "target_r"]


def trades_frame(rows):
    schema = {k: pl.Float64 for k in TRADE_COLS}
    schema.update({"kind": pl.String, "reason": pl.String, "pct": pl.Int64, "side": pl.Int64, "touch_ts": pl.Int64,
                   "sig_ts": pl.Int64, "entry_ts": pl.Int64, "exit_ts": pl.Int64})
    df = pl.DataFrame([{k: r[k] for k in TRADE_COLS} for r in rows], schema=schema)
    df = add_costs(df)
    return df.with_columns(
        pl.from_epoch("entry_ts", time_unit="s").dt.replace_time_zone("UTC").alias("entry_time"),
        pl.from_epoch("entry_ts", time_unit="s").dt.date().alias("day"),
    )


# ----------------------------------------------------------------------------
# random control
# ----------------------------------------------------------------------------
def random_control(trades: pl.DataFrame, data_dir, F, target_r, runs=C.RANDOM_RUNS, seed=C.RANDOM_SEED,
                   allowed_days=None, log=print):
    """For each real trade: `runs` random entries in the same month and same UTC hour of day,
    same side, same stop size in ATR, same target and costs. Returns {cost: array(runs) of avg R}."""
    if trades.height == 0:
        return {lv: np.full(runs, np.nan) for lv in C.COSTS}
    rng = np.random.default_rng(seed)
    sums = {lv: np.zeros(runs) for lv in C.COSTS}
    t = trades.with_columns(pl.col("entry_time").dt.strftime("%Y-%m").alias("ym"))
    allowed = set(allowed_days) if allowed_days else None
    for ym in sorted(t["ym"].unique().to_list()):
        sub = t.filter(pl.col("ym") == ym)
        y, m = map(int, ym.split("-"))
        first = date(y, m, 1)
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        ndays = (nxt - first).days
        days_ok = [k for k in range(ndays) if (allowed is None or first + timedelta(days=k) in allowed)
                   and os.path.exists(os.path.join(data_dir, "seconds", f"{(first + timedelta(days=k)).isoformat()}.parquet"))]
        if not days_ok:
            continue
        D = load_dense(data_dir, first, ndays + 1)          # +1 day so exits can run past month end
        pidx = np.flatnonzero(D.present)
        pad = C.TIME_EXIT_S + 1800
        # arrays padded at the end so every window of `pad` seconds exists
        h = np.concatenate([D.h, np.full(pad, np.nan)])
        l = np.concatenate([D.l, np.full(pad, np.nan)])
        o = np.concatenate([D.o, np.full(pad, np.nan)])
        prs = np.concatenate([D.present, np.zeros(pad, bool)])
        for r in sub.iter_rows(named=True):
            hour = r["entry_time"].hour
            side = r["side"]
            dk = rng.choice(days_ok, size=runs)
            sec = dk * DAY + hour * 3600 + rng.integers(0, 3600, size=runs)
            j = np.searchsorted(pidx, sec)                   # first trade at/after the random second
            okm = j < len(pidx)
            j = np.where(okm, j, len(pidx) - 1)
            ei = pidx[j]
            entry = o[ei]
            atr = F.atr_at(D.base + ei)
            risk = r["risk_atr"] * atr
            stop = np.round((entry - side * risk) / C.TICK) * C.TICK
            risk = side * (entry - stop)
            target = np.round((entry + side * target_r * risk) / C.TICK) * C.TICK
            exit_px = _vector_exits(o, h, l, prs, ei, side, stop, target)
            pnl = side * (exit_px - entry)
            for lv, cfg in C.COSTS.items():
                cost = cfg["fee"] * (entry + exit_px) + 2 * cfg["slip_ticks"] * C.TICK
                rnet = (pnl - cost) / risk
                rnet = np.where(okm & np.isfinite(rnet), rnet, 0.0)
                sums[lv] += rnet
        log(f"    random control {ym}: {sub.height} trades x {runs}")
    return {lv: sums[lv] / trades.height for lv in C.COSTS}


def _vector_exits(o, h, l, pr, ei, side, stop, target, chunk=2000):
    out = np.empty(len(ei))
    ar = np.arange(C.TIME_EXIT_S)
    tail = np.arange(C.TIME_EXIT_S, C.TIME_EXIT_S + 1800)
    for s in range(0, len(ei), chunk):
        e = ei[s:s + chunk]
        st, tg = stop[s:s + chunk, None], target[s:s + chunk, None]
        W = e[:, None] + ar
        Hh, Ll = h[W], l[W]
        with np.errstate(invalid="ignore"):
            if side == 1:
                sh, th = Ll <= st, Hh >= tg + C.TICK - 1e-9
            else:
                sh, th = Hh >= st, Ll <= tg - C.TICK + 1e-9
        anyh = sh | th
        hit = anyh.any(axis=1)
        i = np.argmax(anyh, axis=1)
        rows = np.arange(len(e))
        is_stop = sh[rows, i]
        stop_px = np.minimum(st[:, 0], Ll[rows, i]) if side == 1 else np.maximum(st[:, 0], Hh[rows, i])
        px = np.where(is_stop, stop_px, tg[:, 0])
        # time exit: first trade at/after +3600
        T = e[:, None] + tail
        pt = pr[T]
        has = pt.any(axis=1)
        ti = np.argmax(pt, axis=1)
        tpx = np.where(has, o[T[rows, ti]], o[e])
        out[s:s + chunk] = np.where(hit, px, tpx)
    return out


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def day_bootstrap(trades: pl.DataFrame, days, col, runs=C.BOOTSTRAP_RUNS, seed=1, ci=C.PASS_CI):
    """Resample DAYS (including days without trades) with replacement; statistic = avg R per trade."""
    if trades.height == 0 or not days:
        return np.nan, np.nan
    g = trades.group_by("day").agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
    m = dict(zip(g["day"].to_list(), zip(g["s"].to_list(), g["n"].to_list())))
    s = np.array([m.get(d, (0.0, 0))[0] for d in days])
    n = np.array([m.get(d, (0.0, 0))[1] for d in days], float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(runs, len(days)))
    S, N = s[idx].sum(axis=1), n[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        stat = S / N
    stat = stat[np.isfinite(stat)]
    a = (1 - ci) / 2
    return float(np.quantile(stat, a)), float(np.quantile(stat, 1 - a))


def summarize(trades: pl.DataFrame, days=None, boot=True):
    out = {"trades": trades.height}
    if trades.height == 0:
        for lv in C.COSTS:
            out.update({f"avg_r_{lv}": np.nan, f"sum_r_{lv}": 0.0, f"ci_lo_{lv}": np.nan, f"ci_hi_{lv}": np.nan,
                        f"cost_r_{lv}": np.nan, f"pf_{lv}": np.nan, f"maxdd_r_{lv}": np.nan})
        out["win_rate"] = np.nan
        return out
    out["win_rate"] = float((trades["reason"] == "target").mean())
    out["long"] = int((trades["side"] == 1).sum())
    out["short"] = int((trades["side"] == -1).sum())
    for lv in C.COSTS:
        r = trades[f"r_{lv}"].to_numpy()
        out[f"avg_r_{lv}"] = float(r.mean())
        out[f"sum_r_{lv}"] = float(r.sum())
        out[f"cost_r_{lv}"] = float(trades[f"cost_r_{lv}"].mean())
        gp, gl = r[r > 0].sum(), -r[r < 0].sum()
        out[f"pf_{lv}"] = float(gp / gl) if gl > 0 else np.nan
        # report only: win = net R > 0 at this cost; break-even win rate = -L / (W - L) with
        # W, L = average net R of winning and losing trades (the win rate at which avg R = 0)
        out[f"win_rate_{lv}"] = float((r > 0).mean())
        W = r[r > 0].mean() if (r > 0).any() else np.nan
        Lo = r[r <= 0].mean() if (r <= 0).any() else np.nan
        out[f"be_win_rate_{lv}"] = float(-Lo / (W - Lo)) if np.isfinite(W) and np.isfinite(Lo) and W > Lo else np.nan
        if f"r_soft_{lv}" in trades.columns:
            rs = trades[f"r_soft_{lv}"].to_numpy()
            out[f"avg_r_soft_{lv}"] = float(rs.mean())
            if boot and days:
                lo, hi = day_bootstrap(trades, days, f"r_soft_{lv}")
                out[f"ci_lo_soft_{lv}"], out[f"ci_hi_soft_{lv}"] = lo, hi
        eq = np.cumsum(r)
        out[f"maxdd_r_{lv}"] = float(np.max(np.maximum.accumulate(np.concatenate([[0], eq]))[1:] - eq))
        if boot and days:
            lo, hi = day_bootstrap(trades, days, f"r_{lv}")
            out[f"ci_lo_{lv}"], out[f"ci_hi_{lv}"] = lo, hi
    return out


def diff_bootstrap(a: pl.DataFrame, b: pl.DataFrame, days, col, runs=C.BOOTSTRAP_RUNS, seed=2, ci=C.PASS_CI):
    """REPORT ONLY. avg R of `a` minus avg R of `b`, with a CI from resampling DAYS (both trade sets
    use the same resampled days). A set with no trades in a resample counts as 0 R (as in the pass
    rules); resamples where `a` has no trades are dropped. Returns (diff, lo, hi)."""
    if not days:
        return np.nan, np.nan, np.nan

    def per_day(t):
        if t.height == 0:
            return np.zeros(len(days)), np.zeros(len(days))
        g = t.group_by("day").agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
        m = dict(zip(g["day"].to_list(), zip(g["s"].to_list(), g["n"].to_list())))
        return (np.array([m.get(d, (0.0, 0))[0] for d in days]),
                np.array([m.get(d, (0.0, 0))[1] for d in days], float))

    sa, na = per_day(a)
    sb, nb = per_day(b)
    if na.sum() == 0:
        return np.nan, np.nan, np.nan

    def avg(S, N):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(N > 0, S / np.where(N > 0, N, 1), 0.0)

    point = float(avg(sa.sum(), na.sum()) - avg(sb.sum(), nb.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(days), size=(runs, len(days)))
    NA = na[idx].sum(axis=1)
    d = avg(sa[idx].sum(axis=1), NA) - avg(sb[idx].sum(axis=1), nb[idx].sum(axis=1))
    d = d[NA > 0]
    q = (1 - ci) / 2
    return point, float(np.quantile(d, q)), float(np.quantile(d, 1 - q))
