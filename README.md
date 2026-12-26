# Absorption at a high-volume level: honest backtest

## Conclusion

**NO EDGE FOUND on development and validation.** The main version (p95 / 2R / 0.25 ATR buffer) lost money at
every cost level on both splits: average R at cost (b) was -0.265 on development (2,359 trades) and -0.367 on
validation (798 trades). It did worse than the level-only and absorption-only controls and its own reverse, and all
18 grid settings were negative, so the selection rule fell back to the main version.

**The final test was deliberately not run.** The idea had already failed, and the test split (2026-09-19 to
2026-11-30) is kept unseen for a different future idea. Do not run `python run.py --final` for this idea.

Main limits:
- Bitcoin perpetual futures on Binance, not Nasdaq futures (different hours, participants, tick size and costs).
- HVN, touch and absorption use my own definitions, not the TikTok creator's hidden indicator settings.
- No order book data: absorption is inferred from aggressor trade volume only. Funding is ignored.

Full results: `results\report.html`.


Research only. There is no live trading, no API keys and no order code.

It tests one question: does "absorption at a high-volume node (HVN)" have a real edge on
Binance BTCUSDT perpetual futures, beyond controls that remove one part of the idea at a time?
The definitions in `config.py` are an approximation of an idea seen on TikTok. The creator's
paid indicators and settings are unknown, so this tests the idea, not the creator's results.

## Files
| file | what it does |
|---|---|
| `config.py` | every setting, the grid, the selection rule and the pass rules (fixed before results) |
| `data.py` | downloads aggTrades day by day, verifies checksums, writes compact Parquet, deletes raw files |
| `engine.py` | 15 s / 5 min bars, ATR, hourly HVN levels and absorption thresholds, candidate signals |
| `sim.py` | 1-second exit simulation, costs, controls (level-only, absorption-only, random, reverse), stats |
| `run.py` | splits, main version, 18-setting grid, pre-registered choice, locked `--final` test |
| `report.py` | `report.html` (self-contained) and 20 random trade charts |
| `tests/` | pytest: aggressor side, no look-ahead, HVN past-only, hand-made trades, planted absorption, random walk |

## Setup (Windows PowerShell)
```powershell
cd C:\Users\ayaan\absorption-backtest
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m pytest -q                   # all tests must pass before looking at any result
```

## 1. Trial on 3 days (outside the study period)
```powershell
python data.py download --start 2026-12-20 --end 2026-12-22 --data data_trial
python run.py --data data_trial
python data.py estimate --data data_trial   # download size, disk and time for the full period
```

## 2. Full study (about 7 GB download, deleted after conversion; about 0.8 GB kept)
```powershell
python data.py download        # resumable: run it again after an interruption
python data.py report          # missing days and gaps (never filled)
python run.py                  # features, candidates, main version, 18-setting grid, chosen version
```
Open `results\report.html`. The final test has not run yet at this point.

## 3. The final test (ONCE)
```powershell
python run.py --final
```
It tests the main and the chosen version on the last 20% of days, writes
`results\final_<UTC time>.log` and prints one verdict: PASS, NO EDGE FOUND or NOT ENOUGH TRADES.
It refuses to run a second time (`--rerun-final` overrides it, and the log records that).
It warns if `config.py` or the code changed after the version was chosen. After the final
test, `python run.py` also refuses to redo development.

## Outputs (`results\`)
* `report.html`: verdict, results by split and cost level, controls side by side, all 18 grid
  settings, equity curves in R, monthly, long vs short, trades at each filter step, random-trade charts
* `trades.csv`: every strategy trade, including all losers. `control_trades_*.csv` holds the controls.
* `charts\trade_01.png` .. `trade_20.png`: randomly chosen trades (fixed seed)
* `chosen.json`, `state.json`, `final.json`, `final_*.log`

Times are UTC. Funding payments are ignored.
