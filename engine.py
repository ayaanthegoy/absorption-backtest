"""Features and candidate signals. No look-ahead anywhere:

* 15 s and 5 min bars are built from the per-second files.
* ATR at time t uses only 5-minute bars that have CLOSED by t.
* HVN levels for hour H use only minutes before H. The bucket size is fixed at H.
* Absorption thresholds for hour H use only 4-bar windows that closed by H.
* A touch at second t uses data up to and including second t.
* A signal at a 15 s bar close c uses data before c. Entry is the first trade at or after c + 1 s.

Candidates are written for the strategy and for the controls. Which candidates
become trades (one position at a time, level cooldown, stop/target) is decided in sim.py.
"""
import os
import time
from collections import deque
from datetime import date, timedelta

import numpy as np
import polars as pl

import config as C
from data import day_start_ms, minutes_path, seconds_path

DAY = 86400
PCTS = sorted(set(C.GRID["abs_pct"]) | {C.ABS_PCT})


# ----------------------------------------------------------------------------
# dense per-second arrays
# ----------------------------------------------------------------------------
class Dense:
    """Per-second arrays on a dense grid. Prices are NaN and volumes 0 where a second
    had no trades. This is a lookup grid only: nothing is filled or invented."""

    def __init__(self, base, n):
        self.base = base
        self.n = n
        self.o = np.full(n, np.nan)
        self.h = np.full(n, np.nan)
        self.l = np.full(n, np.nan)
        self.c = np.full(n, np.nan)
        self.bv = np.zeros(n)
        self.sv = np.zeros(n)
        self.present = np.zeros(n, bool)

    def fill_from(self, df):
        idx = df["sec"].to_numpy() - self.base
        m = (idx >= 0) & (idx < self.n)
        idx = idx[m]
        for name in ("o", "h", "l", "c", "bv", "sv"):
            getattr(self, name)[idx] = df[name].to_numpy()[m]
        self.present[idx] = True

    def finalize(self):
        pidx = np.flatnonzero(self.present)
        self._pidx = pidx
        return self

    def next_present(self, i):
        """Index of the first second >= i with trades, or -1."""
        j = np.searchsorted(self._pidx, i)
        return int(self._pidx[j]) if j < len(self._pidx) else -1


def load_dense(data_dir, start_day: date, ndays: int):
    base = day_start_ms(start_day) // 1000
    d = Dense(base, ndays * DAY)
    for k in range(ndays):
        p = seconds_path(data_dir, start_day + timedelta(days=k))
        if os.path.exists(p):
            d.fill_from(pl.read_parquet(p))
    return d.finalize()


def available_days(data_dir):
    sd = os.path.join(data_dir, "seconds")
    if not os.path.isdir(sd):
        return []
    return sorted(date.fromisoformat(f[:10]) for f in os.listdir(sd) if f.endswith(".parquet"))


# ----------------------------------------------------------------------------
# global features
# ----------------------------------------------------------------------------
def _bars(df, size):
    return (
        df.with_columns(((pl.col("sec") // size) * size).alias("t"))
        .group_by("t", maintain_order=True)
        .agg(pl.col("o").first(), pl.col("h").max(), pl.col("l").min(), pl.col("c").last(),
             pl.col("bv").sum(), pl.col("sv").sum())
        .sort("t")
    )


def wilder_atr(h, l, c, n):
    prev_c = np.concatenate([[np.nan], c[:-1]])
    tr = np.fmax(h - l, np.fmax(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    atr = np.full(len(tr), np.nan)
    if len(tr) >= n:
        atr[n - 1] = tr[:n].mean()
        for i in range(n, len(tr)):
            atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
    return atr


class Features:
    """Loaded global features: ATR, 15 s bars (dense), hourly thresholds and levels."""

    def __init__(self, work_dir):
        b5 = pl.read_parquet(os.path.join(work_dir, "atr5m.parquet"))
        self.atr_end = b5["t_end"].to_numpy()
        self.atr_val = b5["atr"].to_numpy()
        b15 = pl.read_parquet(os.path.join(work_dir, "bars15.parquet"))
        t = b15["t"].to_numpy()
        self.base15 = int(t[0])
        n = int((t[-1] - t[0]) // C.SIGNAL_BAR_S + 1)
        k = (t - self.base15) // C.SIGNAL_BAR_S
        self.n15 = n
        self.c15 = np.full(n, np.nan); self.c15[k] = b15["c"].to_numpy()
        self.h15 = np.full(n, np.nan); self.h15[k] = b15["h"].to_numpy()
        self.l15 = np.full(n, np.nan); self.l15[k] = b15["l"].to_numpy()
        self.bv15 = np.zeros(n); self.bv15[k] = b15["bv"].to_numpy()
        self.sv15 = np.zeros(n); self.sv15[k] = b15["sv"].to_numpy()
        self.p15 = np.zeros(n, bool); self.p15[k] = True
        w = C.ABS_BARS
        self.sv4 = rolling_sum(self.sv15, w)
        self.bv4 = rolling_sum(self.bv15, w)
        self.hi4 = rolling_nanmax(self.h15, w)
        self.lo4 = rolling_nanmin(self.l15, w)
        th = pl.read_parquet(os.path.join(work_dir, "thresholds.parquet"))
        self.thr = {}
        for row in th.iter_rows(named=True):
            self.thr[row["hour"]] = row
        lv = pl.read_parquet(os.path.join(work_dir, "levels.parquet"))
        self.levels = {}
        for row in lv.iter_rows(named=True):
            self.levels.setdefault(row["hour"], []).append(row)

    def atr_at(self, ts):
        ts = np.asarray(ts)
        i = np.searchsorted(self.atr_end, ts, side="right") - 1
        out = np.where(i >= 0, self.atr_val[np.clip(i, 0, None)], np.nan)
        return out

    def bar_index(self, close_ts):
        """15 s bar that CLOSES at close_ts."""
        return (close_ts - C.SIGNAL_BAR_S - self.base15) // C.SIGNAL_BAR_S


def rolling_sum(x, w):
    cs = np.concatenate([[0.0], np.cumsum(x)])
    out = np.full(len(x), np.nan)
    out[w - 1:] = cs[w:] - cs[:-w]
    return out


def _shifted_stack(x, w):
    n = len(x)
    st = np.full((w, n), np.nan)
    for s in range(w):
        st[s, s:] = x[: n - s]
    return st


def rolling_nanmax(x, w):
    st = _shifted_stack(x, w)
    with np.errstate(all="ignore"):
        out = np.fmax.reduce(st, axis=0)
    out[: w - 1] = np.nan
    return out


def rolling_nanmin(x, w):
    st = _shifted_stack(x, w)
    with np.errstate(all="ignore"):
        out = np.fmin.reduce(st, axis=0)
    out[: w - 1] = np.nan
    return out


def build_features(data_dir, work_dir, days=None, log=print):
    """Pass 1: bars, ATR, thresholds. Pass 2: hourly HVN levels (streaming over days)."""
    os.makedirs(work_dir, exist_ok=True)
    days = days or available_days(data_dir)
    t0 = time.time()
    b15s, b5s = [], []
    for i, d in enumerate(days, 1):
        s = pl.read_parquet(seconds_path(data_dir, d))
        b15s.append(_bars(s, C.SIGNAL_BAR_S))
        b5s.append(_bars(s, C.ATR_BAR_S))
        if i % 30 == 0 or i == len(days):
            log(f"  bars: {i}/{len(days)} days ({time.time()-t0:.0f}s)")
    b15 = pl.concat(b15s).sort("t")
    b5 = pl.concat(b5s).sort("t")
    b15.write_parquet(os.path.join(work_dir, "bars15.parquet"))
    atr = wilder_atr(b5["h"].to_numpy(), b5["l"].to_numpy(), b5["c"].to_numpy(), C.ATR_LEN)
    b5 = b5.with_columns((pl.col("t") + C.ATR_BAR_S).alias("t_end"), pl.Series("atr", atr))
    b5.select("t", "t_end", "o", "h", "l", "c", "atr").write_parquet(os.path.join(work_dir, "atr5m.parquet"))

    # ---- absorption thresholds per hour (windows closed by the hour start) ----
    t = b15["t"].to_numpy()
    base = int(t[0])
    n = int((t[-1] - base) // C.SIGNAL_BAR_S + 1)
    k = (t - base) // C.SIGNAL_BAR_S
    sv = np.zeros(n); sv[k] = b15["sv"].to_numpy()
    bv = np.zeros(n); bv[k] = b15["bv"].to_numpy()
    pres = np.zeros(n, bool); pres[k] = True
    sv4 = rolling_sum(sv, C.ABS_BARS)
    bv4 = rolling_sum(bv, C.ABS_BARS)
    close_t = base + (np.arange(n) + 1) * C.SIGNAL_BAR_S
    nwin = C.ABS_LOOKBACK_S // C.SIGNAL_BAR_S
    first_hour = (base // 3600 + 1) * 3600
    last_hour = (int(t[-1]) // 3600) * 3600
    rows = []
    for H in range(first_hour, last_hour + 1, 3600):
        j1 = np.searchsorted(close_t, H, side="right")        # windows closing <= H
        j0 = max(j1 - nwin, C.ABS_BARS - 1)
        if j1 - j0 < nwin or pres[j1 - nwin:j1].mean() < C.MIN_PROFILE_COVERAGE:
            continue
        r = {"hour": H}
        for p in PCTS:
            r[f"sv{p}"] = float(np.percentile(sv4[j0:j1], p))
            r[f"bv{p}"] = float(np.percentile(bv4[j0:j1], p))
        rows.append(r)
    pl.DataFrame(rows).write_parquet(os.path.join(work_dir, "thresholds.parquet"))
    log(f"  thresholds: {len(rows)} hours")

    # ---- HVN levels per hour ----
    c15 = b15["c"].to_numpy()
    atr_end = b5["t_end"].to_numpy()
    prof = deque()                                   # (hour, ptick array, vol array, n_minutes)
    lv_rows = []
    for i, d in enumerate(days, 1):
        m = pl.read_parquet(minutes_path(data_dir, d)).with_columns(
            ((pl.col("minute") * 60) // 3600 * 3600).alias("hour"))
        hp = m.group_by(["hour", "ptick"]).agg(pl.col("vol").sum()).sort(["hour", "ptick"])
        mc = m.group_by("hour").agg(pl.col("minute").n_unique().alias("nmin"))
        mc = dict(zip(mc["hour"].to_list(), mc["nmin"].to_list()))
        day0 = day_start_ms(d) // 1000
        for H in range(day0, day0 + DAY, 3600):
            # levels for hour H from the 24 hourly profiles before H
            window = [p for p in prof if H - C.PROFILE_LOOKBACK_S <= p[0] < H]
            nmin = sum(p[3] for p in window)
            if nmin >= C.MIN_PROFILE_COVERAGE * C.PROFILE_LOOKBACK_S / 60:
                j = np.searchsorted(t, H, side="left") - 1          # last 15 s bar starting before H
                ai = np.searchsorted(atr_end, H, side="right") - 1
                if j >= 0 and ai >= 0 and np.isfinite(atr[ai]):
                    lv_rows += hvn_levels(H, float(c15[j]), float(atr[ai]),
                                          np.concatenate([p[1] for p in window]),
                                          np.concatenate([p[2] for p in window]))
            # then add hour H's own profile (used only by later hours)
            sub = hp.filter(pl.col("hour") == H)
            prof.append((H, sub["ptick"].to_numpy(), sub["vol"].to_numpy(), mc.get(H, 0)))
            while prof and prof[0][0] < H + 3600 - C.PROFILE_LOOKBACK_S:
                prof.popleft()
        if i % 30 == 0 or i == len(days):
            log(f"  levels: {i}/{len(days)} days ({time.time()-t0:.0f}s)")
    schema = {"hour": pl.Int64, "rank": pl.Int64, "peak": pl.Float64, "lo": pl.Float64, "hi": pl.Float64,
              "atr_h": pl.Float64, "bucket": pl.Float64, "vol": pl.Float64}
    pl.DataFrame(lv_rows, schema=schema).write_parquet(os.path.join(work_dir, "levels.parquet"))
    log(f"  levels: {len(lv_rows)} rows")


def hvn_levels(H, price, atr_h, pticks, vols):
    """Volume profile -> up to N_LEVELS peaks >= LEVEL_MIN_SEP_ATR apart. Pure function (tested)."""
    bt = max(1, int(round(C.BUCKET_FRAC * price / C.TICK)))       # bucket in ticks
    bins = pticks // bt
    b0 = bins.min()
    v = np.bincount(bins - b0, weights=vols)
    k = C.SMOOTH_BUCKETS
    s = np.convolve(v, np.ones(k) / k, mode="same")
    pad = np.concatenate([[-np.inf], s, [-np.inf]])
    peak = (pad[1:-1] > pad[:-2]) & (pad[1:-1] >= pad[2:]) & (s > 0)
    cand = np.flatnonzero(peak)
    cand = cand[np.argsort(-s[cand], kind="stable")]
    kept = []
    for c in cand:
        px = ((c + b0) * bt + bt / 2.0) * C.TICK
        if all(abs(px - q) >= C.LEVEL_MIN_SEP_ATR * atr_h for q, _ in kept):
            kept.append((px, s[c]))
        if len(kept) == C.N_LEVELS:
            break
    hw = C.ZONE_HALF_ATR * atr_h
    return [{"hour": H, "rank": r, "peak": px, "lo": px - hw, "hi": px + hw, "atr_h": atr_h,
             "bucket": bt * C.TICK, "vol": float(vol)} for r, (px, vol) in enumerate(kept)]


# ----------------------------------------------------------------------------
# candidates (Phase A)
# ----------------------------------------------------------------------------
def _roll_prev(x, w, fn):
    s = pl.Series(x).fill_nan(None)
    r = s.rolling_max(w, min_samples=1) if fn == "max" else s.rolling_min(w, min_samples=1)
    return r.shift(1).fill_null(np.nan).to_numpy()


def _ffill_prev(x):
    return pl.Series(x).fill_nan(None).forward_fill().shift(1).fill_null(np.nan).to_numpy()


def day_candidates(F: Features, data_dir, day: date):
    """All candidates whose decision time falls on `day`. Returns (rows, funnel_counts)."""
    D = load_dense(data_dir, day - timedelta(days=1), 3)
    base = D.base
    day0 = base + DAY
    rmaxH = _roll_prev(D.h, C.TOUCH_AWAY_S, "max")
    rminL = _roll_prev(D.l, C.TOUCH_AWAY_S, "min")
    lowPrev = _ffill_prev(D.l)
    highPrev = _ffill_prev(D.h)
    atr_s = F.atr_at(base + np.arange(D.n))
    rows = []
    cnt = {"touches_long": 0, "touches_short": 0}
    for p in PCTS:
        cnt[f"signals_p{p}"] = 0

    for H in range(day0, day0 + DAY, 3600):
        levels = F.levels.get(H, [])
        i0 = H - base
        sl = slice(i0, i0 + 3600)
        pr, l, h, a = D.present[sl], D.l[sl], D.h[sl], atr_s[sl]
        for lv in levels:
            with np.errstate(invalid="ignore"):
                long_m = pr & (l <= lv["hi"]) & (lowPrev[sl] > lv["hi"]) & (rmaxH[sl] >= lv["hi"] + C.TOUCH_AWAY_ATR * a)
                short_m = pr & (h >= lv["lo"]) & (highPrev[sl] < lv["lo"]) & (rminL[sl] <= lv["lo"] - C.TOUCH_AWAY_ATR * a)
            for side, m in ((1, long_m), (-1, short_m)):
                last = -10 ** 12
                for off in np.flatnonzero(m):
                    t0 = H + int(off)
                    if t0 - last < C.SIGNAL_WINDOW_S:          # same touch still open
                        continue
                    last = t0
                    cnt["touches_long" if side == 1 else "touches_short"] += 1
                    rows += touch_candidates(F, D, atr_s, lv, side, t0, cnt)

    rows += absorption_only_candidates(F, D, atr_s, day0)
    return rows, cnt


def _cand(kind, pct, side, t0, sig, D, extreme, atr, lv):
    s = D.next_present(sig + C.ENTRY_DELAY_S - D.base) if kind != "level_only" else D.next_present(sig - D.base)
    if s < 0 or not np.isfinite(atr) or not np.isfinite(extreme):
        return None
    return {"kind": kind, "pct": pct, "side": side, "touch_ts": t0, "sig_ts": sig,
            "entry_ts": D.base + s, "entry_px": float(D.o[s]), "extreme": float(extreme), "atr": float(atr),
            "peak": lv["peak"] if lv else np.nan, "zone_lo": lv["lo"] if lv else np.nan,
            "zone_hi": lv["hi"] if lv else np.nan,
            "level_hw": C.ZONE_HALF_ATR * lv["atr_h"] if lv else np.nan}


def touch_candidates(F, D, atr_s, lv, side, t0, cnt):
    out = []
    ti = t0 - D.base
    # running extreme since the touch (inclusive), over the 10-minute window + one bar
    seg_l = D.l[ti: ti + C.SIGNAL_WINDOW_S + C.SIGNAL_BAR_S]
    seg_h = D.h[ti: ti + C.SIGNAL_WINDOW_S + C.SIGNAL_BAR_S]
    with np.errstate(all="ignore"):
        run_ext = np.fmin.accumulate(seg_l) if side == 1 else np.fmax.accumulate(seg_h)

    # level-only control: enter 60 s after the touch (decision at t0 + 60)
    dec = t0 + C.LEVEL_ONLY_DELAY_S
    ext = run_ext[C.LEVEL_ONLY_DELAY_S - 1] if len(run_ext) >= C.LEVEL_ONLY_DELAY_S else np.nan
    c = _cand("level_only", 0, side, t0, dec, D, ext, atr_s[dec - D.base] if dec - D.base < D.n else np.nan, lv)
    if c:
        out.append(c)

    # strategy: first 15 s bar close c in (t0, t0 + 600] meeting absorption
    found = {}
    c_first = (t0 // C.SIGNAL_BAR_S + 1) * C.SIGNAL_BAR_S
    for cts in range(c_first, t0 + C.SIGNAL_WINDOW_S + 1, C.SIGNAL_BAR_S):
        k = F.bar_index(cts)
        if k < 0 or k >= F.n15:
            break
        ext = run_ext[cts - 1 - t0]
        atr = atr_s[cts - D.base] if cts - D.base < D.n else np.nan
        if not np.isfinite(ext) or not np.isfinite(atr):
            continue
        if side == 1 and ext < lv["lo"] - C.ABS_MAX_PIERCE_ATR * atr:
            break                                         # pierced too far: touch is dead
        if side == -1 and ext > lv["hi"] + C.ABS_MAX_PIERCE_ATR * atr:
            break
        thr = F.thr.get(((cts - C.SIGNAL_BAR_S) // 3600) * 3600)
        if thr is None or not F.p15[k]:
            continue
        vol4 = F.sv4[k] if side == 1 else F.bv4[k]
        close_ok = F.c15[k] >= lv["peak"] if side == 1 else F.c15[k] <= lv["peak"]
        if not close_ok:
            continue
        for p in PCTS:
            if p not in found and vol4 >= thr[("sv" if side == 1 else "bv") + str(p)]:
                found[p] = True
                cnt[f"signals_p{p}"] += 1
                cc = _cand("strategy", p, side, t0, cts, D, ext, atr, lv)
                if cc:
                    out.append(cc)
        if len(found) == len(PCTS):
            break
    return out


def absorption_only_candidates(F, D, atr_s, day0):
    """Same absorption test on every 15 s bar of the day, only where the window is
    >= ABS_ONLY_MIN_DIST_ATR from every zone of that hour. The 4-bar window's range
    stands in for the zone: close at/above its midpoint (long), stop beyond its extreme."""
    out = []
    k0 = (day0 - F.base15) // C.SIGNAL_BAR_S
    k1 = k0 + DAY // C.SIGNAL_BAR_S
    k0, k1 = max(k0, C.ABS_BARS - 1), min(k1, F.n15)
    if k1 <= k0:
        return out
    for H in range(day0, day0 + DAY, 3600):
        levels = F.levels.get(H, [])
        thr = F.thr.get(H)
        if not levels or thr is None:
            continue
        ks = np.arange(max(k0, (H - F.base15) // C.SIGNAL_BAR_S), min(k1, (H + 3600 - F.base15) // C.SIGNAL_BAR_S))
        if len(ks) == 0:
            continue
        cts = F.base15 + (ks + 1) * C.SIGNAL_BAR_S
        atr = atr_s[cts - D.base]
        lo4, hi4, cl = F.lo4[ks], F.hi4[ks], F.c15[ks]
        mid = (lo4 + hi4) / 2
        far = np.ones(len(ks), bool)
        for lv in levels:
            d = C.ABS_ONLY_MIN_DIST_ATR * atr
            with np.errstate(invalid="ignore"):
                far &= (hi4 < lv["lo"] - d) | (lo4 > lv["hi"] + d)
        for side in (1, -1):
            vol4 = F.sv4[ks] if side == 1 else F.bv4[ks]
            with np.errstate(invalid="ignore"):
                base_m = F.p15[ks] & far & np.isfinite(atr) & ((cl >= mid) if side == 1 else (cl <= mid))
            for p in PCTS:
                m = base_m & (vol4 >= thr[("sv" if side == 1 else "bv") + str(p)])
                for j in np.flatnonzero(m):
                    ext = lo4[j] if side == 1 else hi4[j]
                    c = _cand("abs_only", p, side, int(cts[j]) - C.ABS_BARS * C.SIGNAL_BAR_S, int(cts[j]),
                              D, ext, atr[j], None)
                    if c:
                        out.append(c)
    return out


CAND_SCHEMA = {"kind": pl.String, "pct": pl.Int64, "side": pl.Int64, "touch_ts": pl.Int64, "sig_ts": pl.Int64,
               "entry_ts": pl.Int64, "entry_px": pl.Float64, "extreme": pl.Float64, "atr": pl.Float64,
               "peak": pl.Float64, "zone_lo": pl.Float64, "zone_hi": pl.Float64, "level_hw": pl.Float64}


def build_candidates(data_dir, work_dir, days, log=print):
    F = Features(work_dir)
    t0 = time.time()
    allrows, funnel = [], []
    for i, d in enumerate(days, 1):
        rows, cnt = day_candidates(F, data_dir, d)
        allrows += rows
        cnt["day"] = d.isoformat()
        funnel.append(cnt)
        if i % 10 == 0 or i == len(days):
            log(f"  candidates: {i}/{len(days)} days, {len(allrows)} rows ({time.time()-t0:.0f}s)")
    df = pl.DataFrame(allrows, schema=CAND_SCHEMA)
    df.write_parquet(os.path.join(work_dir, "candidates.parquet"))
    pl.DataFrame(funnel).write_parquet(os.path.join(work_dir, "funnel.parquet"))
    return df
