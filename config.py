"""All settings for the absorption-at-HVN backtest.

Everything here was fixed BEFORE any result on the study period was seen.
Changing anything after the final test invalidates it (run.py records a hash
of this file and the code when the version is chosen, and checks it at --final).

The definitions are the user's own approximation of an idea seen on TikTok.
The creator's paid indicators and their settings are unknown.
"""
from datetime import date

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
SYMBOL = "BTCUSDT"
BASE_URL = "https://data.binance.vision/data/futures/um/daily/aggTrades"
TICK = 0.1                       # BTCUSDT USD-M futures price tick

# Latest 12 complete months as of 2026-12-25, plus 2 earlier warm-up days.
STUDY_START = date(2025, 12, 1)
STUDY_END = date(2026, 11, 30)   # inclusive
WARMUP_DAYS = 2

DATA_DIR = "data"                # parquet store (seconds/, minutes/, status.json)
WORK_DIR = "work"                # derived tables (bars, ATR, levels, candidates)
RESULTS_DIR = "results"
GAP_REPORT_SECONDS = 60          # report intra-day gaps with no trades longer than this

# ----------------------------------------------------------------------------
# Main version definitions
# ----------------------------------------------------------------------------
SIGNAL_BAR_S = 15
ATR_BAR_S = 300
ATR_LEN = 14
PROFILE_LOOKBACK_S = 24 * 3600
BUCKET_FRAC = 0.0002             # 0.02% of price, rounded to the tick, fixed per hour
SMOOTH_BUCKETS = 3
N_LEVELS = 5
LEVEL_MIN_SEP_ATR = 1.0
ZONE_HALF_ATR = 0.25
MIN_PROFILE_COVERAGE = 0.9       # an hour needs >=90% of the previous 24h of minutes with data

TOUCH_AWAY_ATR = 1.0             # price was >= 1 ATR beyond the zone ...
TOUCH_AWAY_S = 3600              # ... at some point in the previous 60 minutes
ABS_BARS = 4                     # absorption window: last 4 signal bars
ABS_LOOKBACK_S = 24 * 3600       # percentile taken over 4-bar windows from previous 24h
ABS_PCT = 95
ABS_MAX_PIERCE_ATR = 0.25        # price may not trade more than this beyond the zone
SIGNAL_WINDOW_S = 600            # signal within 10 minutes of the touch
ENTRY_DELAY_S = 1                # first trade >= 1 s after the signal bar closes

STOP_BUFFER_ATR = 0.25           # beyond the most extreme price since the touch
TARGET_R = 2.0
TIME_EXIT_S = 3600
LEVEL_COOLDOWN_S = 3600          # a traded level is unusable for 60 minutes after the exit

# Controls
LEVEL_ONLY_DELAY_S = 60          # level-only control enters 60 s after every valid touch
ABS_ONLY_MIN_DIST_ATR = 1.0      # absorption-only control: window >= 1 ATR from every zone
RANDOM_RUNS = 1000
RANDOM_SEED = 12345

# ----------------------------------------------------------------------------
# Costs, PER SIDE (charged on entry and on exit)
# ----------------------------------------------------------------------------
# (c) Binance USD-M standard (VIP 0) taker fee checked 2026-12-25: 0.05%. Same as the prompt.
COSTS = {
    "a": {"label": "zero", "fee": 0.0, "slip_ticks": 0},
    "b": {"label": "0.005%/side", "fee": 0.00005, "slip_ticks": 0},
    "c": {"label": "0.05%/side + 1 tick", "fee": 0.0005, "slip_ticks": 1},
}

# ----------------------------------------------------------------------------
# Splits and grid
# ----------------------------------------------------------------------------
SPLIT_FRACS = (0.6, 0.2, 0.2)    # development / validation / final test, by day
GRID = {
    "abs_pct": [90, 95, 98],
    "target_r": [1.5, 2.0, 3.0],
    "stop_buffer_atr": [0.25, 0.5],
}
MAIN_VERSION = {"abs_pct": ABS_PCT, "target_r": TARGET_R, "stop_buffer_atr": STOP_BUFFER_ATR}

# Pre-registered selection rule (applied by run.py, no judgement after the fact):
#  1. For every grid setting, neighbourhood score = mean development avg R at cost (b)
#     over the setting and its direct neighbours (one step in one dimension).
#  2. Shortlist the 3 best neighbourhood scores that have >= SELECT_MIN_TRADES_DEV trades.
#  3. From the shortlist, pick the best validation avg R at cost (b).
#  4. If that validation avg R is not above zero, the chosen version is the main version.
SELECT_SHORTLIST = 3
SELECT_MIN_TRADES_DEV = 30

# The verdict is given for the CHOSEN version (it is the one a trader would use).
# The main version is tested once as well and reported beside it, but it cannot
# turn a failing verdict into a pass.
PRIMARY_VERSION = "chosen"

# ----------------------------------------------------------------------------
# Pass rules (final test, cost level b). ALL must hold.
# ----------------------------------------------------------------------------
PASS_COST = "b"
PASS_MIN_TRADES = 100
PASS_CI = 0.95                   # day-bootstrap CI of avg R; lower end must be > 0
BOOTSTRAP_RUNS = 10000
PASS_BEAT_RANDOM_PCT = 95        # avg R above this percentile of the random runs
# plus: avg R above the level-only control and above the absorption-only control

CHART_TRADES = 20
CHART_SEED = 7
