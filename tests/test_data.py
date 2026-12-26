import polars as pl

import data


def _csv(header, unit="ms"):
    t = 1797984000025 if unit == "ms" else 1797984000025000
    rows = [
        f"1,100.0,2.0,1,1,{t},true",      # buyer is maker -> SELLER aggressed
        f"2,101.0,3.0,2,2,{t + (1 if unit=='ms' else 1000)},false",  # BUYER aggressed
        f"3,99.0,5.0,3,3,{t + (1500 if unit=='ms' else 1500000)},True",
    ]
    h = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n" if header else ""
    return (h + "\n".join(rows) + "\n").encode()


def test_aggressor_side():
    df, info = data.parse_aggtrades_csv(_csv(True))
    sec, mins = data.aggregate(df)
    s0 = sec.row(0, named=True)
    assert s0["sv"] == 2.0          # is_buyer_maker=true -> sell aggressor
    assert s0["bv"] == 3.0          # is_buyer_maker=false -> buy aggressor
    s1 = sec.row(1, named=True)
    assert s1["sv"] == 5.0 and s1["bv"] == 0.0
    assert s0["o"] == 100.0 and s0["c"] == 101.0 and s0["h"] == 101.0 and s0["l"] == 100.0
    assert float(mins["vol"].sum()) == 10.0


def test_header_and_units():
    a, ia = data.parse_aggtrades_csv(_csv(True, "ms"))
    b, ib = data.parse_aggtrades_csv(_csv(False, "ms"))
    c, ic = data.parse_aggtrades_csv(_csv(False, "us"))
    assert ia["has_header"] and not ib["has_header"]
    assert ia["ts_unit"] == "ms" and ic["ts_unit"] == "us"
    assert a["ts_ms"].to_list() == b["ts_ms"].to_list() == c["ts_ms"].to_list()
    assert a["is_buyer_maker"].to_list() == [True, False, True]


def test_gaps():
    from datetime import date
    d = date(2026, 1, 1)
    s0 = data.day_start_ms(d) // 1000
    secs = list(range(s0, s0 + 100)) + list(range(s0 + 300, s0 + 86400))
    g = data.find_gaps(secs, d, 60)
    assert g == [[s0 + 100, s0 + 299, 200]]
