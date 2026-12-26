"""Run the study.

  python run.py                 # prepare features/candidates, then development + validation work
  python run.py --final         # the ONE final test (main + chosen version). Writes a dated log.
  python run.py --data data_trial --random-runs 200    # pipeline check on the trial store

The final test is locked: it refuses to run again unless --rerun-final is given, and it
warns if config.py or the code changed since the version was chosen.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl

import config as C
import engine
import report
import sim

CODE_FILES = ["config.py", "data.py", "engine.py", "sim.py", "run.py"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def paths(data_dir):
    name = os.path.basename(os.path.normpath(data_dir))
    if name == C.DATA_DIR:
        return C.WORK_DIR, C.RESULTS_DIR
    return f"{name}_work", f"{name}_results"


def code_hash():
    h = hashlib.sha256()
    for f in CODE_FILES:
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------
# days and splits
# ----------------------------------------------------------------------------
def usable_days(data_dir):
    """Days whose previous day is also present (24 h of history for levels and thresholds).
    On the main store, only days inside the study period."""
    av = engine.available_days(data_dir)
    s = set(av)
    days = [d for d in av if d - timedelta(days=1) in s]
    if os.path.basename(os.path.normpath(data_dir)) == C.DATA_DIR:
        days = [d for d in days if C.STUDY_START <= d <= C.STUDY_END]
    return days


def split_days(days):
    n = len(days)
    a = int(round(n * C.SPLIT_FRACS[0]))
    b = int(round(n * (C.SPLIT_FRACS[0] + C.SPLIT_FRACS[1])))
    return {"dev": days[:a], "val": days[a:b], "test": days[b:]}


def in_days(df, days):
    return df.filter(pl.from_epoch("sig_ts", time_unit="s").dt.date().is_in(days))


# ----------------------------------------------------------------------------
# one version + controls on one split
# ----------------------------------------------------------------------------
def evaluate(cands, store, F, data_dir, days, ver, with_controls, random_runs, tag):
    pct, tr, sb = ver["abs_pct"], ver["target_r"], ver["stop_buffer_atr"]
    sub = in_days(cands, days)
    strat = sub.filter((pl.col("kind") == "strategy") & (pl.col("pct") == pct))
    trades, funnel = sim.run_version(strat, store, tr, sb)
    out = {"version": ver, "summary": sim.summarize(trades, days), "funnel": funnel}
    res = {"trades": trades}
    if with_controls:
        lo, f_lo = sim.run_version(sub.filter(pl.col("kind") == "level_only"), store, tr, sb)
        ab, f_ab = sim.run_version(sub.filter((pl.col("kind") == "abs_only") & (pl.col("pct") == pct)),
                                   store, tr, sb, use_cooldown=False)
        rv = sim.reverse_trades(trades, store, tr)
        log(f"  {tag}: random control ({random_runs} runs)")
        rnd = sim.random_control(trades, data_dir, F, tr, runs=random_runs, allowed_days=days, log=log)
        out["controls"] = {
            "level_only": {"summary": sim.summarize(lo, days), "funnel": f_lo},
            "abs_only": {"summary": sim.summarize(ab, days), "funnel": f_ab},
            "reverse": {"summary": sim.summarize(rv, days)},
            "random": {lv: {"mean": float(np.nanmean(v)), "p95": float(np.nanpercentile(v, 95)),
                            "p05": float(np.nanpercentile(v, 5)), "values": [float(x) for x in v]}
                       for lv, v in rnd.items()},
        }
        # REPORT ONLY (never used by select() or verdict()): strategy minus control, day-bootstrap CI
        out["diffs"] = {name: {lv: dict(zip(("diff", "lo", "hi"), sim.diff_bootstrap(trades, t, days, f"r_{lv}")))
                               for lv in C.COSTS}
                        for name, t in (("level_only", lo), ("abs_only", ab))}
        res.update({"level_only": lo, "abs_only": ab, "reverse": rv})
    s = out["summary"]
    log(f"  {tag}: {s['trades']} trades, avg R (b) = {s.get('avg_r_b', float('nan')):.3f}")
    return out, res


def _ctl_avg(ctl, cost):
    """A control with no trades is flat: 0 R."""
    v = ctl["summary"].get(f"avg_r_{cost}", np.nan)
    return v if np.isfinite(v) else 0.0


def verdict(ev, cost):
    s = ev["summary"]
    ctl = ev["controls"]
    n = s["trades"]
    avg = s.get(f"avg_r_{cost}", np.nan)
    checks = {
        f"trades >= {C.PASS_MIN_TRADES}": n >= C.PASS_MIN_TRADES,
        "avg R > 0": bool(avg > 0),
        f"{int(C.PASS_CI*100)}% CI lower end > 0 (day bootstrap)": bool(s.get(f"ci_lo_{cost}", np.nan) > 0),
        "beats level-only control": bool(avg > _ctl_avg(ctl["level_only"], cost)),
        "beats absorption-only control": bool(avg > _ctl_avg(ctl["abs_only"], cost)),
        f"beats {C.PASS_BEAT_RANDOM_PCT}% of random runs": bool(
            avg > np.nanpercentile(ctl["random"][cost]["values"], C.PASS_BEAT_RANDOM_PCT)),
    }
    if n < C.PASS_MIN_TRADES:
        v = "NOT ENOUGH TRADES"
    elif all(checks.values()):
        v = "PASS"
    else:
        v = "NO EDGE FOUND"
    return v, checks


# ----------------------------------------------------------------------------
# selection rule (pre-registered in config.py)
# ----------------------------------------------------------------------------
def combos():
    out = []
    for p in C.GRID["abs_pct"]:
        for t in C.GRID["target_r"]:
            for b in C.GRID["stop_buffer_atr"]:
                out.append({"abs_pct": p, "target_r": t, "stop_buffer_atr": b})
    return out


def neighbours(v):
    out = []
    for k, vals in C.GRID.items():
        i = vals.index(v[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                n = dict(v); n[k] = vals[j]; out.append(n)
    return out


def key(v):
    return f"p{v['abs_pct']}_t{v['target_r']}_b{v['stop_buffer_atr']}"


def select(grid):
    by = {key(g["version"]): g for g in grid}
    rows = []
    for g in grid:
        v = g["version"]
        vals = [by[key(x)]["dev"]["avg_r_b"] for x in [v] + neighbours(v)]
        vals = [x for x in vals if np.isfinite(x)]
        score = float(np.mean(vals)) if vals else np.nan
        g["neigh_score"] = score
        rows.append(g)
    elig = [g for g in rows if g["dev"]["trades"] >= C.SELECT_MIN_TRADES_DEV and np.isfinite(g["neigh_score"])]
    elig.sort(key=lambda g: -g["neigh_score"])
    short = elig[: C.SELECT_SHORTLIST]
    note = ""
    if not short:
        return dict(C.MAIN_VERSION), [], "no grid setting had enough development trades: chosen = main version"
    best = max(short, key=lambda g: g["val"]["avg_r_b"] if np.isfinite(g["val"]["avg_r_b"]) else -np.inf)
    if not (np.isfinite(best["val"]["avg_r_b"]) and best["val"]["avg_r_b"] > 0):
        return dict(C.MAIN_VERSION), [key(g["version"]) for g in short], \
            "no shortlisted setting had validation avg R (b) above zero: chosen = main version"
    return dict(best["version"]), [key(g["version"]) for g in short], note


# ----------------------------------------------------------------------------
def stage_prepare(data_dir, work_dir, force):
    days_all = engine.available_days(data_dir)
    if not days_all:
        sys.exit(f"no data in {data_dir}/ - run data.py download first")
    t0 = time.time()
    if force or not os.path.exists(os.path.join(work_dir, "levels.parquet")):
        log(f"Building features from {len(days_all)} days")
        engine.build_features(data_dir, work_dir, days_all, log=log)
    if force or not os.path.exists(os.path.join(work_dir, "candidates.parquet")):
        days = usable_days(data_dir)
        log(f"Building candidates for {len(days)} usable days")
        engine.build_candidates(data_dir, work_dir, days, log=log)
    log(f"prepare done in {time.time()-t0:.0f}s")


def funnel_for(work_dir, days):
    f = pl.read_parquet(os.path.join(work_dir, "funnel.parquet"))
    f = f.filter(pl.col("day").is_in([d.isoformat() for d in days]))
    return {c: int(f[c].sum()) for c in f.columns if c != "day"}


def trades_out(res, split, version_name):
    t = res["trades"]
    return t.with_columns(pl.lit(split).alias("split"), pl.lit(version_name).alias("version"))


def stage_develop(data_dir, work_dir, results_dir, random_runs):
    os.makedirs(results_dir, exist_ok=True)
    if glob.glob(os.path.join(results_dir, "final_*.log")):
        sys.exit("The final test has already been run. Re-running development now would change the "
                 "chosen version after seeing the final result. Refusing.")
    days = usable_days(data_dir)
    sp = split_days(days)
    log(f"Splits: dev {len(sp['dev'])} days, val {len(sp['val'])} days, test {len(sp['test'])} days (test untouched)")
    cands = pl.read_parquet(os.path.join(work_dir, "candidates.parquet"))
    store = sim.SecondStore(data_dir)
    F = engine.Features(work_dir)
    state = {"created": datetime.now(timezone.utc).isoformat(), "data_dir": data_dir,
             "splits": {k: [v[0].isoformat(), v[-1].isoformat(), len(v)] if v else [None, None, 0]
                        for k, v in sp.items()},
             "random_runs": random_runs}
    tr_all, ctl_all = [], []

    log("1) Main version on DEVELOPMENT")
    main = {}
    for split in ("dev", "val"):
        if not sp[split]:
            continue
        ev, res = evaluate(cands, store, F, data_dir, sp[split], C.MAIN_VERSION, True, random_runs, f"main/{split}")
        ev["filter_funnel"] = funnel_for(work_dir, sp[split])
        main[split] = ev
        tr_all.append(trades_out(res, split, "main"))
        for k in ("level_only", "abs_only", "reverse"):
            ctl_all.append(trades_out({"trades": res[k]}, split, f"main:{k}"))
    state["main"] = main

    log("2) Grid of 18 on development (and validation, used only for the pre-registered choice)")
    grid = []
    for v in combos():
        g = {"version": v}
        for split in ("dev", "val"):
            if sp[split]:
                ev, _ = evaluate(cands, store, F, data_dir, sp[split], v, False, 0, f"grid {key(v)}/{split}")
                g[split] = ev["summary"]
            else:
                g[split] = sim.summarize(pl.DataFrame(), None)
        grid.append(g)
    chosen, shortlist, note = select(grid)
    state["grid"] = grid
    state["chosen"] = {"version": chosen, "shortlist": shortlist, "note": note}
    log(f"3) Chosen version: {key(chosen)} {note}")

    chosen_ev = {}
    for split in ("dev", "val"):
        if not sp[split]:
            continue
        ev, res = evaluate(cands, store, F, data_dir, sp[split], chosen, True, random_runs, f"chosen/{split}")
        ev["filter_funnel"] = funnel_for(work_dir, sp[split])
        chosen_ev[split] = ev
        tr_all.append(trades_out(res, split, "chosen"))
        for k in ("level_only", "abs_only", "reverse"):
            ctl_all.append(trades_out({"trades": res[k]}, split, f"chosen:{k}"))
    state["chosen_eval"] = chosen_ev

    with open(os.path.join(results_dir, "chosen.json"), "w") as f:
        json.dump({"chosen": chosen, "main": C.MAIN_VERSION, "code_hash": code_hash(),
                   "locked_at": datetime.now(timezone.utc).isoformat(), "note": note}, f, indent=1)
    with open(os.path.join(results_dir, "state.json"), "w") as f:
        json.dump(state, f, indent=1, default=str)
    write_trades(results_dir, tr_all, ctl_all, "dev_val")
    report.build(results_dir, data_dir, work_dir)
    log(f"Report: {os.path.join(results_dir, 'report.html')}")


def write_trades(results_dir, tr_all, ctl_all, tag):
    def fmt(dfs):
        dfs = [d for d in dfs if d.height]
        if not dfs:
            return None
        d = pl.concat(dfs, how="diagonal_relaxed")
        return d.with_columns(
            pl.from_epoch("entry_ts", time_unit="s").dt.strftime("%Y-%m-%d %H:%M:%S").alias("entry_time"),
            pl.from_epoch("exit_ts", time_unit="s").dt.strftime("%Y-%m-%d %H:%M:%S").alias("exit_time"),
            pl.from_epoch("sig_ts", time_unit="s").dt.strftime("%Y-%m-%d %H:%M:%S").alias("signal_time"),
            pl.from_epoch("touch_ts", time_unit="s").dt.strftime("%Y-%m-%d %H:%M:%S").alias("touch_time"),
        ).drop("day")
    t = fmt(tr_all)
    c = fmt(ctl_all)
    if t is not None:
        t.write_csv(os.path.join(results_dir, f"trades_{tag}.csv"))
    if c is not None:
        c.write_csv(os.path.join(results_dir, f"control_trades_{tag}.csv"))
    # trades.csv = every strategy trade run so far (dev/val, plus test after --final)
    parts = [pl.read_csv(p, infer_schema_length=0) for p in sorted(glob.glob(os.path.join(results_dir, "trades_*.csv")))]
    if parts:
        pl.concat(parts, how="diagonal_relaxed").write_csv(os.path.join(results_dir, "trades.csv"))


def stage_final(data_dir, work_dir, results_dir, random_runs, rerun):
    prev = sorted(glob.glob(os.path.join(results_dir, "final_*.log")))
    if prev:
        print("=" * 78)
        print("WARNING: the final test has ALREADY been run:")
        for p in prev:
            print("   ", p)
        print("Running it again and acting on the new result is data snooping.")
        print("=" * 78)
        if not rerun:
            sys.exit("Refusing. Pass --rerun-final if you really mean it (it will be recorded).")
    cp = os.path.join(results_dir, "chosen.json")
    if not os.path.exists(cp):
        sys.exit("Run development first (python run.py) so a version is chosen and locked.")
    with open(cp) as f:
        lock = json.load(f)
    changed = lock["code_hash"] != code_hash()
    if changed:
        print("WARNING: config.py or the code changed since the version was chosen "
              f"({lock['code_hash']} -> {code_hash()}). This is recorded in the log.")
    days = usable_days(data_dir)
    sp = split_days(days)
    test = sp["test"]
    if not test:
        sys.exit("no test days")
    cands = pl.read_parquet(os.path.join(work_dir, "candidates.parquet"))
    store = sim.SecondStore(data_dir)
    F = engine.Features(work_dir)
    log(f"FINAL TEST on {test[0]} .. {test[-1]} ({len(test)} days)")
    fin = {"run_at": datetime.now(timezone.utc).isoformat(), "test_days": [test[0].isoformat(), test[-1].isoformat(), len(test)],
           "code_changed_since_lock": changed, "rerun": bool(prev), "versions": {}}
    tr_all, ctl_all = [], []
    for name, ver in (("main", lock["main"]), ("chosen", lock["chosen"])):
        ev, res = evaluate(cands, store, F, data_dir, test, ver, True, random_runs, f"{name}/test")
        ev["filter_funnel"] = funnel_for(work_dir, test)
        ev["verdict_b"], ev["checks_b"] = verdict(ev, C.PASS_COST)
        ev["verdict_c"], ev["checks_c"] = verdict(ev, "c")
        fin["versions"][name] = ev
        tr_all.append(trades_out(res, "test", name))
        for k in ("level_only", "abs_only", "reverse"):
            ctl_all.append(trades_out({"trades": res[k]}, "test", f"{name}:{k}"))
    prim = fin["versions"][C.PRIMARY_VERSION]
    fin["verdict"] = prim["verdict_b"]
    fin["survives_c"] = prim["verdict_c"] == "PASS"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(results_dir, "final.json"), "w") as f:
        json.dump(fin, f, indent=1, default=str)
    with open(os.path.join(results_dir, f"final_{stamp}.log"), "w") as f:
        f.write(f"FINAL TEST run {fin['run_at']} (UTC)\n")
        f.write(f"code hash now {code_hash()}, at lock {lock['code_hash']}, changed={changed}, rerun={bool(prev)}\n")
        for name, ev in fin["versions"].items():
            f.write(f"\n[{name}] {key(ev['version'])}\n  verdict (b): {ev['verdict_b']}\n  verdict (c): {ev['verdict_c']}\n")
            for k, v in ev["checks_b"].items():
                f.write(f"    {'OK ' if v else 'NO '} {k}\n")
            s = ev["summary"]
            f.write(f"  trades {s['trades']}, avg R a/b/c = {s.get('avg_r_a')}, {s.get('avg_r_b')}, {s.get('avg_r_c')}\n")
        f.write(f"\nVERDICT ({C.PRIMARY_VERSION} version, cost b): {fin['verdict']}\n")
        f.write(f"Survives cost (c): {'yes' if fin['survives_c'] else 'no'}\n")
    write_trades(results_dir, tr_all, ctl_all, "test")
    report.build(results_dir, data_dir, work_dir)
    print("\n" + "=" * 60)
    print(f"VERDICT: {fin['verdict']}   (survives cost c: {'yes' if fin['survives_c'] else 'no'})")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=C.DATA_DIR)
    ap.add_argument("--final", action="store_true", help="run the one final test")
    ap.add_argument("--rerun-final", action="store_true")
    ap.add_argument("--force-prepare", action="store_true")
    ap.add_argument("--random-runs", type=int, default=C.RANDOM_RUNS)
    args = ap.parse_args()
    work_dir, results_dir = paths(args.data)
    t0 = time.time()
    stage_prepare(args.data, work_dir, args.force_prepare)
    if args.final:
        stage_final(args.data, work_dir, results_dir, args.random_runs, args.rerun_final)
    else:
        stage_develop(args.data, work_dir, results_dir, args.random_runs)
    log(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
