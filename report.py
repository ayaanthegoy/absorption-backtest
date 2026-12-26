"""Builds report.html (self-contained, images embedded) and the trade chart PNGs."""
import base64
import glob
import html
import io
import json
import os
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import config as C

COST_LBL = {k: f"({k}) {v['label']}" for k, v in C.COSTS.items()}


CONCLUSION_HTML = """<div class='verdict NO'>Conclusion: NO EDGE FOUND on development and validation</div>
<ul>
<li>The main version (p95 / 2R / 0.25 ATR buffer) lost money at every cost level on both splits: average R at cost (b)
was -0.265 on development (2,359 trades, 95% CI -0.329 to -0.198) and -0.367 on validation (798 trades).</li>
<li>It did worse than the level-only control, the absorption-only control and its own reverse on both splits.
All 18 grid settings were negative on both splits at every cost level, so the selection rule fell back to the main version.</li>
<li><b>The final test was deliberately not run.</b> The idea had already failed, and the test split
(2026-09-19 .. 2026-11-30) is kept unseen for a different future idea.</li>
</ul>
<p><b>Main limits.</b> (1) This is Bitcoin perpetual futures on Binance, not Nasdaq futures: different hours,
participants, tick size and costs. (2) HVN, touch and absorption use the user's own definitions, not the TikTok
creator's hidden indicator settings, so this tests the idea, not that method. (3) There is no order book data: absorption
is inferred from aggressor trade volume only, with no view of resting limit orders, refills or spoofing. Funding is ignored.</p>"""


def _img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _f(x, nd=3):
    if x is None:
        return "-"
    try:
        if not np.isfinite(x):
            return "-"
    except TypeError:
        return html.escape(str(x))
    return f"{x:.{nd}f}"


def _vkey(v):
    return f"p{v['abs_pct']} / {v['target_r']}R / buf {v['stop_buffer_atr']}"


def _table(head, rows, cls=""):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def _summary_rows(name, s):
    return [name, s["trades"], _f(s.get("win_rate"), 2),
            _f(s.get("avg_r_a")), _f(s.get("avg_r_b")), _f(s.get("avg_r_c")),
            f"[{_f(s.get('ci_lo_b'))}, {_f(s.get('ci_hi_b'))}]",
            _f(s.get("pf_b"), 2), _f(s.get("cost_r_b")), _f(s.get("cost_r_c")), _f(s.get("maxdd_r_b"), 1)]


SUM_HEAD = ["", "trades", "target-hit rate", "avg R (a)", "avg R (b)", "avg R (c)", "95% CI (b), by day",
            "PF (b)", "avg cost R (b)", "avg cost R (c)", "max DD R (b)"]


def _controls_table(ev):
    rows = [_summary_rows("strategy", ev["summary"])]
    ctl = ev.get("controls")
    if not ctl:
        return _table(SUM_HEAD, rows)
    rows.append(_summary_rows("1. level only", ctl["level_only"]["summary"]))
    rows.append(_summary_rows("2. absorption only", ctl["abs_only"]["summary"]))
    rows.append(_summary_rows("4. reverse", ctl["reverse"]["summary"]))
    rnd = ctl["random"]
    rows.append(["3. random (mean / 95th pct of runs)", "-", "-",
                 f"{_f(rnd['a']['mean'])} / {_f(rnd['a']['p95'])}",
                 f"{_f(rnd['b']['mean'])} / {_f(rnd['b']['p95'])}",
                 f"{_f(rnd['c']['mean'])} / {_f(rnd['c']['p95'])}", "-", "-", "-", "-", "-"])
    return _table(SUM_HEAD, rows)


def _report_only(ev):
    """The three report-only tables (soft stops, break-even win rate, differences from controls).
    None of these feed the version choice, the pass rules or the verdict."""
    s = ev["summary"]
    out = ["<div class='ro'><b>Report only</b> (not used for the choice, the pass rules or the verdict)"]
    rows = []
    for lv in C.COSTS:
        rows.append([COST_LBL[lv], _f(s.get(f"avg_r_{lv}")),
                     f"[{_f(s.get(f'ci_lo_{lv}'))}, {_f(s.get(f'ci_hi_{lv}'))}]",
                     _f(s.get(f"avg_r_soft_{lv}")),
                     f"[{_f(s.get(f'ci_lo_soft_{lv}'))}, {_f(s.get(f'ci_hi_soft_{lv}'))}]"])
    out.append("<p class='small'>Strict = the stop fills at the worst price of the second (the rule used everywhere "
               "else). Soft = the stop fills at the stop price, or at the second's open if it opened beyond the stop. "
               "Same trades, only the stop fill price differs.</p>")
    out.append(_table(["cost", "strict avg R", "strict 95% CI", "soft-stop avg R", "soft-stop 95% CI"], rows))
    rows = [[COST_LBL[lv], _f(s.get(f"win_rate_{lv}"), 3), _f(s.get(f"be_win_rate_{lv}"), 3)] for lv in C.COSTS]
    out.append("<p class='small'>Win = net R above zero at that cost (target exits plus time exits that ended in "
               "profit), so this is higher than the target-hit rate in the table above. Break-even win rate = the win rate at which "
               "average R would be zero, given this version's average winning and losing trade at that cost.</p>")
    out.append(_table(["cost", "actual win rate (net R > 0)", "break-even win rate"], rows))
    d = ev.get("diffs")
    if d:
        rows = []
        for name, lbl in (("level_only", "strategy minus level-only"), ("abs_only", "strategy minus absorption-only")):
            for lv in C.COSTS:
                x = d[name][lv]
                rows.append([lbl, COST_LBL[lv], _f(x["diff"]), f"[{_f(x['lo'])}, {_f(x['hi'])}]"])
        out.append("<p class='small'>Average R difference. 95% CI by resampling days (both trade sets on the same "
                   "resampled days; a control with no trades counts as 0 R).</p>")
        out.append(_table(["comparison", "cost", "avg R difference", "95% CI (day bootstrap)"], rows))
    out.append("</div>")
    return "".join(out)


def _funnel(ev):
    ff = ev.get("filter_funnel", {})
    f = ev["funnel"]
    p = ev["version"]["abs_pct"]
    rows = [["valid touches (long + short)", ff.get("touches_long", 0) + ff.get("touches_short", 0)],
            [f"touches with an absorption signal (p{p}) within 10 min", ff.get(f"signals_p{p}", 0)],
            ["candidates with an entry trade found", f["candidates"]],
            ["  dropped: entry already beyond the stop", f["entry_beyond_stop"]],
            ["  dropped: a position was already open", f["position_open"]],
            ["  dropped: level in 60-min cooldown", f["level_cooldown"]],
            ["trades", f["trades"]]]
    return _table(["filter step", "count"], rows)


def _equity_fig(trades, title):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    if trades is not None and trades.height:
        for name, grp in trades.group_by("label", maintain_order=True):
            g = grp.sort("entry_ts")
            for lv, ls in (("a", ":"), ("b", "-"), ("c", "--")):
                ax.plot(np.arange(1, g.height + 1), np.cumsum(g[f"r_{lv}"].to_numpy()), ls,
                        label=f"{name[0]} {COST_LBL[lv]}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(title)
    ax.set_xlabel("trade #")
    ax.set_ylabel("cumulative R")
    ax.legend(fontsize=7, ncol=2)
    return _img(fig)


def _random_fig(ev, title):
    rnd = ev["controls"]["random"]["b"]["values"]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(rnd, bins=40, color="#8899aa")
    ax.axvline(ev["summary"].get("avg_r_b", np.nan), color="crimson", lw=2, label="strategy")
    ax.axvline(np.nanpercentile(rnd, C.PASS_BEAT_RANDOM_PCT), color="k", ls="--", lw=1, label="95th pct")
    ax.set_title(title)
    ax.set_xlabel("avg R per trade at cost (b)")
    ax.legend(fontsize=8)
    return _img(fig)


def _monthly(trades):
    if trades is None or trades.height == 0:
        return "<p>No trades.</p>"
    m = (trades.with_columns(pl.col("entry_time").str.slice(0, 7).alias("month"))
         .group_by(["version", "month"]).agg(pl.len().alias("n"), pl.col("r_b").cast(pl.Float64).sum().alias("sum"),
                                              pl.col("r_b").cast(pl.Float64).mean().alias("avg"))
         .sort(["version", "month"]))
    rows = [[r["version"], r["month"], r["n"], _f(r["sum"], 2), _f(r["avg"])] for r in m.iter_rows(named=True)]
    return _table(["version", "month", "trades", "sum R (b)", "avg R (b)"], rows)


def _long_short(trades):
    if trades is None or trades.height == 0:
        return "<p>No trades.</p>"
    t = trades.with_columns([pl.col(f"r_{lv}").cast(pl.Float64) for lv in C.COSTS])
    g = (t.group_by(["version", "split", "side"])
         .agg(pl.len().alias("n"), *[pl.col(f"r_{lv}").mean().alias(lv) for lv in C.COSTS])
         .sort(["version", "split", "side"]))
    rows = [[r["version"], r["split"], "long" if int(r["side"]) == 1 else "short", r["n"],
             _f(r["a"]), _f(r["b"]), _f(r["c"])] for r in g.iter_rows(named=True)]
    return _table(["version", "split", "side", "trades", "avg R (a)", "avg R (b)", "avg R (c)"], rows)


def trade_charts(trades, data_dir, work_dir, out_dir):
    """20 randomly chosen trades (fixed seed). Returns list of (file, caption)."""
    from sim import SecondStore
    os.makedirs(out_dir, exist_ok=True)
    for old in glob.glob(os.path.join(out_dir, "trade_*.png")):
        os.remove(old)
    if trades is None or trades.height == 0:
        return []
    rng = np.random.default_rng(C.CHART_SEED)
    n = min(C.CHART_TRADES, trades.height)
    pick = np.sort(rng.choice(trades.height, size=n, replace=False))
    store = SecondStore(data_dir)
    b15 = pl.read_parquet(os.path.join(work_dir, "bars15.parquet"))
    out = []
    for i, idx in enumerate(pick):
        r = trades.row(int(idx), named=True)
        g = lambda k: float(r[k]) if r[k] not in (None, "") else np.nan
        ts = lambda k: int(float(r[k]))
        t_touch, t_sig, t_entry, t_exit = ts("touch_ts"), ts("sig_ts"), ts("entry_ts"), ts("exit_ts")
        start = t_touch - 600
        end = t_exit + 300
        o, h, l, c, pr = store.window(start, end - start)
        x = (np.arange(end - start) + start - t_entry) / 60.0
        fig, (ax, axv) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax.vlines(x[pr], l[pr], h[pr], color="#9aa", lw=0.5)
        ax.plot(x[pr], c[pr], color="#234", lw=0.7)
        if np.isfinite(g("zone_lo")):
            ax.axhspan(g("zone_lo"), g("zone_hi"), color="gold", alpha=0.3, label="HVN zone")
            ax.axhline(g("peak"), color="goldenrod", lw=0.8)
        side = int(float(r["side"]))
        ax.axhline(g("stop"), color="red", ls="--", lw=1, label="stop")
        ax.axhline(g("target"), color="green", ls="--", lw=1, label="target")
        ax.axvspan((t_sig - C.ABS_BARS * C.SIGNAL_BAR_S - t_entry) / 60, (t_sig - t_entry) / 60, color="purple",
                   alpha=0.15, label="absorption window")
        ax.axvline((t_touch - t_entry) / 60, color="orange", lw=1, label="touch")
        ax.plot([0], [g("entry_px")], marker="^" if side == 1 else "v", color="blue", ms=10, ls="", label="entry")
        ax.plot([(t_exit - t_entry) / 60], [g("exit_px")], marker="X", color="black", ms=9, ls="", label=f"exit ({r['reason']})")
        ax.set_title(f"#{i+1} {r.get('version','')} {r.get('split','')} {'LONG' if side==1 else 'SHORT'} "
                     f"{datetime.fromtimestamp(t_entry, timezone.utc):%Y-%m-%d %H:%M:%S} UTC   "
                     f"R(b) = {float(r['r_b']):+.2f}")
        ax.legend(fontsize=7, loc="upper left", ncol=4)
        ax.set_ylabel("price")
        bb = b15.filter((pl.col("t") >= start) & (pl.col("t") < end))
        bx = (bb["t"].to_numpy() + C.SIGNAL_BAR_S / 2 - t_entry) / 60
        axv.bar(bx, bb["bv"].to_numpy(), width=0.2, color="green", alpha=0.6, label="aggr. buy / 15 s")
        axv.bar(bx, -bb["sv"].to_numpy(), width=0.2, color="red", alpha=0.6, label="aggr. sell / 15 s")
        axv.axhline(0, color="k", lw=0.5)
        axv.set_xlabel("minutes from entry")
        axv.legend(fontsize=7, loc="upper left")
        fn = os.path.join(out_dir, f"trade_{i+1:02d}.png")
        fig.savefig(fn, dpi=100, bbox_inches="tight")
        plt.close(fig)
        out.append(fn)
    return out


def build(results_dir, data_dir, work_dir):
    with open(os.path.join(results_dir, "state.json")) as f:
        st = json.load(f)
    fin = None
    if os.path.exists(os.path.join(results_dir, "final.json")):
        with open(os.path.join(results_dir, "final.json")) as f:
            fin = json.load(f)
    tp = os.path.join(results_dir, "trades.csv")
    trades = pl.read_csv(tp, infer_schema_length=0) if os.path.exists(tp) else None
    if trades is not None:
        trades = trades.with_columns([pl.col(c).cast(pl.Float64) for c in
                                      ["r_a", "r_b", "r_c", "entry_ts", "exit_ts", "sig_ts", "touch_ts"]])

    css = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1150px;margin:24px auto;color:#222;line-height:1.45}
    table{border-collapse:collapse;margin:8px 0 18px;font-size:13px}td,th{border:1px solid #ccc;padding:3px 7px;text-align:right}
    th{background:#f0f0f0}td:first-child{text-align:left}.verdict{font-size:26px;font-weight:700;padding:14px 18px;border-radius:6px}
    .PASS{background:#d8f5d8}.NO{background:#fde2e2}.NOT{background:#fff1cc}.PENDING{background:#e8eef7}
    .note{background:#f7f7f7;border-left:4px solid #999;padding:8px 12px;font-size:13px}h2{margin-top:34px;border-bottom:1px solid #ddd}
    img{max-width:100%}.ro{border:1px dashed #aab;padding:6px 12px;margin:6px 0 14px;background:#fafbff}.small{font-size:12px;color:#555}"""
    H = [f"<html><head><meta charset='utf-8'><title>Absorption at HVN: backtest report</title><style>{css}</style></head><body>"]
    H.append("<h1>Does absorption at a high-volume level have an edge? (BTCUSDT perpetual, Binance)</h1>")
    H.append(CONCLUSION_HTML)

    # ---- verdict
    if fin:
        v = fin["verdict"]
        cls = v.split()[0]
        H.append(f"<div class='verdict {cls}'>VERDICT: {v}</div>")
        H.append(f"<p><b>Cost level (c)</b> ({C.COSTS['c']['label']}): "
                 f"{'also passes' if fin['survives_c'] else 'does NOT pass'}. "
                 f"Verdict is for the <b>{C.PRIMARY_VERSION}</b> version on the final test "
                 f"({fin['test_days'][0]} .. {fin['test_days'][1]}, {fin['test_days'][2]} days), run {fin['run_at'][:19]} UTC."
                 f"{' <b>The final test had been run before this run.</b>' if fin.get('rerun') else ''}"
                 f"{' <b>The code or config changed after the version was locked.</b>' if fin.get('code_changed_since_lock') else ''}</p>")
        for name, ev in fin["versions"].items():
            rows = [[k, "yes" if ok else "NO"] for k, ok in ev["checks_b"].items()]
            H.append(f"<h3>{name} version ({_vkey(ev['version'])}): {ev['verdict_b']} at (b), {ev['verdict_c']} at (c)</h3>")
            H.append(_table(["pass rule at cost (b)", "met"], rows))
    else:
        H.append("<div class='verdict PENDING'>Final test not run yet</div>"
                 "<p>Only development and validation results are shown. The final test runs once, with "
                 "<code>python run.py --final</code>.</p>")

    H.append("<div class='note'><b>Read this first.</b> The definitions of HVN, touch and absorption are the "
             "user's own approximation. The TikTok creator uses paid indicators with hidden settings, so this tests "
             "the <i>idea</i>, not the creator's method or results. The market is Bitcoin perpetual futures on Binance, "
             "not Nasdaq futures. Funding payments are ignored. Stops fill at the worst price of the second they are "
             "hit (pessimistic); targets need a trade 1 tick beyond. All times UTC.</div>")

    # ---- pass rules + data
    H.append("<h2>Pre-registered pass rules (final test, cost b)</h2><ul>"
             f"<li>at least {C.PASS_MIN_TRADES} trades</li>"
             f"<li>average R after costs above zero and the lower end of the {int(C.PASS_CI*100)}% day-bootstrap CI above zero</li>"
             "<li>better average R than the level-only and absorption-only controls</li>"
             f"<li>better than {C.PASS_BEAT_RANDOM_PCT}% of {st.get('random_runs')} random runs</li></ul>")
    sts = json.load(open(os.path.join(data_dir, "status.json")))
    miss = sorted(sts.get("missing", {}).items())
    gaps = [(d, g) for d, v in sorted(sts["days"].items()) for g in v.get("gaps", [])]
    H.append("<h2>Data</h2>")
    H.append(f"<p>Splits (by day): " + ", ".join(f"{k}: {v[0]} .. {v[1]} ({v[2]} days)" for k, v in st["splits"].items())
             + f". Days stored: {len(sts['days'])}. Missing days: {len(miss)}. Gaps over {C.GAP_REPORT_SECONDS}s without trades: {len(gaps)}.</p>")
    if miss:
        H.append(_table(["missing day", "reason"], [[d, r] for d, r in miss]))
    if gaps:
        H.append(_table(["day", "gap start (UTC)", "gap end", "seconds"],
                        [[d, datetime.fromtimestamp(g[0], timezone.utc).strftime('%H:%M:%S'),
                          datetime.fromtimestamp(g[1], timezone.utc).strftime('%H:%M:%S'), g[2]] for d, g in gaps[:200]]))

    # ---- results by split
    H.append("<h2>Results by split and cost level, with controls side by side</h2>")
    H.append("<p class='small'>Cost levels per side: " + "; ".join(COST_LBL.values()) +
             ". 'avg cost R' = round-trip cost divided by the trade's risk. When it is large, fees eat the edge.</p>")
    blocks = []
    for name, evs in (("main", st.get("main", {})), ("chosen", st.get("chosen_eval", {}))):
        for split, ev in evs.items():
            blocks.append((name, split, ev))
    if fin:
        for name, ev in fin["versions"].items():
            blocks.append((name, "test (FINAL)", ev))
    for name, split, ev in blocks:
        H.append(f"<h3>{name} version ({_vkey(ev['version'])}): {split}</h3>")
        H.append(_controls_table(ev))
        if ev.get("controls"):
            H.append(_report_only(ev))
        H.append("<details><summary>Trades at each filter step</summary>" + _funnel(ev) + "</details>")
        if ev.get("controls"):
            H.append(f"<img src='data:image/png;base64,{_random_fig(ev, f'{name} / {split}: random control')}'>")

    # ---- grid
    H.append("<h2>All 18 grid settings (development, plus validation for the choice)</h2>")
    ch = st["chosen"]
    H.append(f"<p>Chosen by the pre-registered rule: <b>{_vkey(ch['version'])}</b>. Shortlist: "
             f"{', '.join(ch['shortlist']) or '-'}. {html.escape(ch.get('note') or '')}</p>")
    rows = []
    for g in st["grid"]:
        v = g["version"]
        mark = (" (main)" if v == C.MAIN_VERSION else "") + (" (chosen)" if v == ch["version"] else "")
        d, va = g["dev"], g["val"]
        rows.append([_vkey(v) + mark, d["trades"], _f(d.get("avg_r_a")), _f(d.get("avg_r_b")), _f(d.get("avg_r_c")),
                     f"[{_f(d.get('ci_lo_b'))}, {_f(d.get('ci_hi_b'))}]", _f(g.get("neigh_score")),
                     va["trades"], _f(va.get("avg_r_b"))])
    H.append(_table(["setting", "dev trades", "dev avg R (a)", "dev avg R (b)", "dev avg R (c)", "dev 95% CI (b)",
                     "neighbourhood score", "val trades", "val avg R (b)"], rows))

    # ---- equity curves
    H.append("<h2>Equity curves (cumulative R)</h2>")
    if trades is not None and trades.height:
        for ver in ("main", "chosen"):
            t = trades.filter(pl.col("version") == ver).with_columns(
                (pl.lit(ver + " ") + pl.col("split")).alias("label"))
            if t.height:
                H.append(f"<img src='data:image/png;base64,{_equity_fig(t, f'{ver} version, by split')}'>")
    ctp = sorted(glob.glob(os.path.join(results_dir, "control_trades_*.csv")))
    if ctp:
        ct = pl.concat([pl.read_csv(p, infer_schema_length=0) for p in ctp], how="diagonal_relaxed").with_columns(
            [pl.col(c).cast(pl.Float64) for c in ["r_a", "r_b", "r_c", "entry_ts"]])
        ct = ct.with_columns((pl.col("version") + " " + pl.col("split")).alias("label"))
        ct = ct.filter(pl.col("version").str.starts_with("main:"))
        if ct.height:
            H.append(f"<img src='data:image/png;base64,{_equity_fig(ct, 'main version controls, by split')}'>")

    H.append("<h2>Monthly results (cost b)</h2>" + _monthly(trades))
    H.append("<h2>Long vs short</h2>" + _long_short(trades))

    # ---- trade charts
    H.append(f"<h2>{C.CHART_TRADES} randomly chosen trades (seed {C.CHART_SEED}, not picked)</h2>")
    pool = trades.filter(pl.col("version") == "main") if trades is not None else None
    files = trade_charts(pool, data_dir, work_dir, os.path.join(results_dir, "charts"))
    for fn in files:
        with open(fn, "rb") as fh:
            H.append(f"<img src='data:image/png;base64,{base64.b64encode(fh.read()).decode()}'><br>")
    H.append(f"<p class='small'>Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.</p></body></html>")
    with open(os.path.join(results_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(H))
