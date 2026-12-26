import numpy as np

import config as C
import sim

T = C.TICK


def arr(n, val=np.nan):
    return np.full(n, val, float)


def market(n=4000, px=100.0):
    o, h, l = arr(n, px), arr(n, px + 0.5), arr(n, px - 0.5)
    pr = np.ones(n, bool)
    return o, h, l, pr


def test_win():
    o, h, l, pr = market()
    h[100] = 110.2                       # target 110 needs 110.1
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert (off, px, why) == (100, 110.0, "target")


def test_target_needs_tick_beyond():
    o, h, l, pr = market()
    h[100] = 110.0                       # touches target exactly: no fill
    h[200] = 110.1
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert off == 200 and why == "target"


def test_loss_fills_at_worst_price():
    o, h, l, pr = market()
    l[50] = 94.0                         # stop 95 -> fill at the second's low 94
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert (off, px, why) == (50, 94.0, "stop")


def test_short_stop_and_target():
    o, h, l, pr = market()
    h[70] = 106.0
    off, px, why = sim.simulate_exit(o, h, l, pr, -1, 105.0, 90.0)
    assert (off, px, why) == (70, 106.0, "stop")
    o, h, l, pr = market()
    l[80] = 89.9
    assert sim.simulate_exit(o, h, l, pr, -1, 105.0, 90.0) == (80, 90.0, "target")


def test_same_second_counts_as_stop():
    o, h, l, pr = market()
    h[30], l[30] = 120.0, 90.0
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert (off, px, why) == (30, 90.0, "stop")


def test_time_exit():
    o, h, l, pr = market()
    pr[C.TIME_EXIT_S:C.TIME_EXIT_S + 5] = False
    o[C.TIME_EXIT_S + 5] = 101.3
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert (off, px, why) == (C.TIME_EXIT_S + 5, 101.3, "time")


def test_missing_seconds_never_trigger():
    o, h, l, pr = market()
    h[10], l[10], pr[10] = np.nan, np.nan, False
    off, px, why = sim.simulate_exit(o, h, l, pr, 1, 95.0, 110.0)
    assert why == "time"


def test_vector_exits_match_scalar():
    rng = np.random.default_rng(3)
    n = 20000
    c = 100 + np.cumsum(rng.normal(0, 0.05, n))
    o = np.round(c / T) * T
    h, l = o + 0.1, o - 0.1
    pr = rng.random(n) > 0.05
    h[~pr] = l[~pr] = o[~pr] = np.nan
    ei = np.flatnonzero(pr[:10000])[::97]
    for side in (1, -1):
        stop = np.round((o[ei] - side * 0.8) / T) * T
        tgt = np.round((o[ei] + side * 1.6) / T) * T
        v = sim._vector_exits(o, h, l, pr, ei, side, stop, tgt)
        for k, e in enumerate(ei):
            _, px, _ = sim.simulate_exit(o[e:], h[e:], l[e:], pr[e:], side, stop[k], tgt[k])
            assert abs(v[k] - px) < 1e-9


def test_costs_in_r():
    import polars as pl
    df = pl.DataFrame({"entry_px": [100.0], "exit_px": [102.0], "pnl_px": [2.0], "risk": [1.0]})
    out = sim.add_costs(df)
    assert out["r_a"][0] == 2.0
    assert abs(out["r_b"][0] - (2.0 - 0.00005 * 202)) < 1e-12
    assert abs(out["r_c"][0] - (2.0 - 0.0005 * 202 - 2 * C.TICK)) < 1e-12


# ---------------------------------------------------------------------------
# report-only additions
# ---------------------------------------------------------------------------
def test_soft_stop_fill():
    # long, stop 95: second opened above the stop and traded through -> soft fill at the stop
    assert sim.soft_stop_px(99.0, 95.0, 1) == 95.0
    # second opened below the stop (gap) -> soft fill at the open
    assert sim.soft_stop_px(94.5, 95.0, 1) == 94.5
    # short mirror
    assert sim.soft_stop_px(101.0, 105.0, -1) == 105.0
    assert sim.soft_stop_px(105.7, 105.0, -1) == 105.7


def _frame(rs, days):
    import polars as pl
    return pl.DataFrame({"day": days, "r_b": rs})


def test_break_even_win_rate():
    import polars as pl
    from datetime import date
    # 2R winners and -1R losers: break-even win rate = 1/3
    rs = [2.0, -1.0, -1.0, 2.0, -1.0]
    t = pl.DataFrame({"r_a": rs, "r_b": rs, "r_c": rs, "cost_r_a": [0.0]*5, "cost_r_b": [0.0]*5,
                      "cost_r_c": [0.0]*5, "reason": ["target"]*5, "side": [1]*5,
                      "day": [date(2026, 1, 1)]*5})
    s = sim.summarize(t, None, boot=False)
    assert abs(s["be_win_rate_b"] - 1/3) < 1e-12
    assert abs(s["win_rate_b"] - 0.4) < 1e-12
    # avg R > 0 exactly when the actual win rate beats the break-even rate
    assert (s["avg_r_b"] > 0) == (s["win_rate_b"] > s["be_win_rate_b"])


def test_diff_bootstrap():
    from datetime import date, timedelta
    days = [date(2026, 1, 1) + timedelta(days=k) for k in range(60)]
    rng = np.random.default_rng(0)
    a = _frame(list(0.5 + rng.normal(0, 0.1, 60)), days)
    b = _frame(list(0.0 + rng.normal(0, 0.1, 60)), days)
    d, lo, hi = sim.diff_bootstrap(a, b, days, "r_b", runs=2000)
    assert abs(d - (a["r_b"].mean() - b["r_b"].mean())) < 1e-12
    assert lo < d < hi and lo > 0.4
    # a control with no trades counts as 0 R
    import polars as pl
    empty = pl.DataFrame({"day": [], "r_b": []}, schema={"day": pl.Date, "r_b": pl.Float64})
    d0, lo0, hi0 = sim.diff_bootstrap(a, empty, days, "r_b", runs=500)
    assert abs(d0 - a["r_b"].mean()) < 1e-12


def test_soft_columns_in_trades_frame():
    """exit_px_soft flows into r_soft_*; with a stop that filled at the low, soft R is never worse."""
    row = {k: 0.0 for k in sim.TRADE_COLS}
    row.update({"kind": "strategy", "reason": "stop", "pct": 95, "side": 1, "touch_ts": 0, "sig_ts": 0,
                "entry_ts": 1_767_225_600, "exit_ts": 1_767_225_700, "entry_px": 100.0, "stop": 95.0,
                "risk": 5.0, "exit_px": 94.0, "exit_px_soft": 95.0, "pnl_px": -6.0})
    df = sim.trades_frame([row])
    assert abs(df["r_a"][0] - (-1.2)) < 1e-9
    assert abs(df["r_soft_a"][0] - (-1.0)) < 1e-9
    assert df["r_soft_b"][0] >= df["r_b"][0]


def test_two_win_rate_definitions():
    """'win_rate' = share of target exits; 'win_rate_<cost>' = share with net R > 0 at that cost.
    A time exit in profit counts for the second but not the first (labelled differently in the report)."""
    import polars as pl
    from datetime import date
    rs = [2.0, -1.0, 0.4, -1.0]                       # target, stop, profitable time exit, stop
    t = pl.DataFrame({"r_a": rs, "r_b": rs, "r_c": rs, "cost_r_a": [0.0]*4, "cost_r_b": [0.0]*4,
                      "cost_r_c": [0.0]*4, "reason": ["target", "stop", "time", "stop"], "side": [1]*4,
                      "day": [date(2026, 1, 1)]*4})
    s = sim.summarize(t, None, boot=False)
    assert s["win_rate"] == 0.25 and s["win_rate_b"] == 0.5
