#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Isolated Gold FRVP Dual-Sector Engine
================================================================
Runs TWO completely isolated Gold (XAU/USD) FRVP backtesting sectors side-by-side
on the exact same historical months (Nov 2026 -> Jan 2025) so you can compare
real expectancy, win rate, drawdown, and profit factor head-to-head:

  Sector A: FRVP 5m Intraday (Booming Bulls Prev-Day Open -> 10:30 UTC / 4PM IST)
            - Strict polarity: VAH = Sell-only, VAL = Buy-only
            - Trap-reclaim with calibrated ATR tolerance buffers
            - Max 2 attempts/day; stop for day immediately after 1 winner
            - Compares Fixed 1:1.5R, Fixed 1:2R, and 1:3R Step-Trail

  Sector B: FRVP 1H Swing (Rolling 72H / 3-Day Value Area)
            - Strict polarity: VAH = Sell-only, VAL = Buy-only
            - 4H EMA 13/55 steep-trend filter (blocks counter-trend Gold blowups)
            - Trap-reclaim with calibrated ATR tolerance buffers
            - Compares Fixed 1:2R, Playbook Default (50% @ 1:2R + 13 EMA trail),
              and X4 Adaptive Trail

Outputs (isolated in results/frvp/ & state/frvp_state.json):
  - results/frvp/frvp_5m_trades.csv
  - results/frvp/frvp_1h_trades.csv
  - results/frvp/frvp_comparison_report.json
  - state/frvp_state.json

API Safety:
  - Uses only 3 Twelve Data calls per 5H run (2x 5min half-month chunks + 1x 1h chunk),
    paced at 8.5s with 62s retry on 429 rate limits (~15 calls/day total).
"""

import os
import sys
import time
import json
import math
import calendar
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ==============================================================================
# CONFIGURATION & GUARDRAILS
# ==============================================================================
SYMBOL = "XAU/USD"
GOLD_SPREAD_PTS = 0.35          # Conservative spot Gold spread deducted on entry
MAX_SPREAD_SL_RATIO = 0.12      # Playbook cap: Spread <= 12% of SL distance
FRVP_ROWS = 24                  # TradingView FRVP default row size
FRVP_VA_PCT = 0.70              # TradingView 70% Value Area
API_SLEEP_SEC = 8.5             # Keeps well below Twelve Data 8 req/min free cap

# Expectancy Gate Thresholds (for promoting a sector into Repo 1 Live Alerts)
GATE_MIN_EXPECTANCY = 0.15      # >= +0.15R / trade after spread
GATE_MIN_PF = 1.35              # >= 1.35 Profit Factor
GATE_MIN_TRADES = 40            # Minimum statistical sample size

STATE_DIR = Path("state")
RESULTS_DIR = Path("results/frvp")
STATE_FILE = STATE_DIR / "frvp_state.json"
CSV_5M = RESULTS_DIR / "frvp_5m_trades.csv"
CSV_1H = RESULTS_DIR / "frvp_1h_trades.csv"
REPORT_JSON = RESULTS_DIR / "frvp_comparison_report.json"


def build_month_queue():
    """23-month rolling backtest queue: Nov 2026 down to Jan 2025."""
    months = []
    y, m = 2026, 11
    while (y, m) >= (2025, 1):
        months.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return months


# ==============================================================================
# STATE & TELEGRAM HELPERS
# ==============================================================================
def load_state():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "queue": build_month_queue(),
        "completed": [],
        "skipped": [],
        "last_run_utc": None,
        "vol_mode_5m": "unknown",
        "vol_mode_1h": "unknown",
    }


def save_state(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[TG SKIP] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text[:4000],
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=20)
        if r.status_code != 200:
            print(f"[TG WARN] Status {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"[TG WARN] Send error: {e}")


# ==============================================================================
# TWELVE DATA FETCHER (SAFE CHUNKING FOR 5000-BAR LIMIT)
# ==============================================================================
_last_api_ts = 0.0


def fetch_td_chunk(symbol, interval, start_dt, end_dt, api_key, retries=2):
    """Fetch a single OHLC(V) chunk from Twelve Data with pacing & 429 retry."""
    global _last_api_ts
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "start_date": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "outputsize": 5000,
        "timezone": "UTC",
        "order": "ASC",
        "apikey": api_key,
    }

    for attempt in range(retries + 1):
        elapsed = time.time() - _last_api_ts
        if _last_api_ts > 0 and elapsed < API_SLEEP_SEC:
            time.sleep(API_SLEEP_SEC - elapsed)
        _last_api_ts = time.time()

        try:
            resp = requests.get(url, params=params, timeout=30)
            data = resp.json()
        except Exception as e:
            print(f"[TD ERR] {symbol} {interval} network error: {e}")
            if attempt < retries:
                time.sleep(10)
                continue
            return pd.DataFrame()

        code = data.get("code")
        if resp.status_code == 429 or code == 429:
            print(f"[TD 429] Rate limited on {symbol} {interval}; sleeping 62s...")
            time.sleep(62)
            continue

        if data.get("status") != "ok" or "values" not in data:
            msg = data.get("message", "no values returned")
            print(f"[TD SKIP] {symbol} {interval} {start_dt:%Y-%m-%d}->{end_dt:%Y-%m-%d}: {msg}")
            return pd.DataFrame()

        df = pd.DataFrame(data["values"])
        if df.empty:
            return pd.DataFrame()

        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        else:
            df["volume"] = 0.0

        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime")
        df = df.drop_duplicates(subset=["datetime"]).reset_index(drop=True)
        return df

    return pd.DataFrame()


def fetch_month_data(month_str, api_key):
    """
    Fetch Gold 5m (in 2 safe half-month chunks to stay under 5000 bars/req)
    and Gold 1H (single chunk with 10-day warmup for 4H EMAs & 72H FRVP).
    Total API cost: 3 requests per month.
    """
    y, m = map(int, month_str.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    m_start = datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc)
    m_end = datetime(y, m, last_day, 23, 59, 59, tzinfo=timezone.utc)

    # 5m Chunk 1: 3-day warmup before month start -> day 16 23:55 UTC (~4,000 bars max)
    c1_start = m_start - timedelta(days=3)
    c1_end = datetime(y, m, 16, 23, 55, 0, tzinfo=timezone.utc)
    # 5m Chunk 2: day 17 00:00 UTC -> month end + 1 day forward buffer for trade exit
    c2_start = datetime(y, m, 17, 0, 0, 0, tzinfo=timezone.utc)
    c2_end = m_end + timedelta(days=1)

    df5_a = fetch_td_chunk(SYMBOL, "5min", c1_start, c1_end, api_key)
    df5_b = fetch_td_chunk(SYMBOL, "5min", c2_start, c2_end, api_key)

    frames_5m = [d for d in [df5_a, df5_b] if not d.empty]
    if frames_5m:
        df_5m = (
            pd.concat(frames_5m, ignore_index=True)
            .drop_duplicates(subset=["datetime"])
            .sort_values("datetime")
            .reset_index(drop=True)
        )
    else:
        df_5m = pd.DataFrame()

    # 1H Chunk: 14-day warmup before month start -> month end + 10 days for swing exits
    h_start = m_start - timedelta(days=14)
    h_end = m_end + timedelta(days=10)
    df_1h = fetch_td_chunk(SYMBOL, "1h", h_start, h_end, api_key)

    return df_5m, df_1h, m_start, m_end


# ==============================================================================
# TECHNICAL HELPERS & TRUE FRVP ENGINE (VOLUME + TPO FALLBACK)
# ==============================================================================
def add_atr_and_ema(df):
    df = df.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    return df


def compute_frvp(highs, lows, volumes, num_rows=FRVP_ROWS, va_pct=FRVP_VA_PCT):
    """
    Computes Fixed Range Volume Profile (VAH, VAL, POC) over a slice of candles.
    - Uses real volume if positive volume data is present.
    - Seamlessly falls back to Range-Weighted TPO activity proxy if spot feed
      omits volume (0.0), matching Market Profile value-area structure.
    Returns: (vah, val, poc, vol_mode) or (None, None, None, "none")
    """
    if len(highs) < 10:
        return None, None, None, "none"

    p_min = float(np.min(lows))
    p_max = float(np.max(highs))
    if not np.isfinite(p_min) or not np.isfinite(p_max) or p_max <= p_min:
        return None, None, None, "none"

    edges = np.linspace(p_min, p_max, num_rows + 1)
    step = (p_max - p_min) / num_rows
    bin_vol = np.zeros(num_rows, dtype=np.float64)

    has_vol = float(np.sum(volumes)) > 0.0
    vol_mode = "volume" if has_vol else "tpo_proxy"

    for h, l, v in zip(highs, lows, volumes):
        if h < l:
            h, l = l, h
        b_lo = max(0, min(num_rows - 1, int((l - p_min) / step)))
        b_hi = max(0, min(num_rows - 1, int((h - p_min) / step)))
        span = (b_hi - b_lo) + 1
        # If spot feed lacks volume, weight by candle activity (1.0 + normalized range)
        weight = float(v) if has_vol else (1.0 + max(0.0, h - l) / max(step, 1e-9))
        if weight <= 0:
            weight = 1.0
        bin_vol[b_lo : b_hi + 1] += weight / span

    total_vol = float(np.sum(bin_vol))
    if total_vol <= 0:
        return None, None, None, "none"

    poc_idx = int(np.argmax(bin_vol))
    target_vol = total_vol * va_pct

    lo_idx = poc_idx
    hi_idx = poc_idx
    acc_vol = float(bin_vol[poc_idx])

    # Standard TradingView 2-bin expansion from POC until >= 70% captured
    while acc_vol < target_vol and (lo_idx > 0 or hi_idx < num_rows - 1):
        up_vol = 0.0
        up_steps = 0
        if hi_idx < num_rows - 1:
            u1 = hi_idx + 1
            u2 = min(num_rows - 1, hi_idx + 2)
            up_vol = float(np.sum(bin_vol[u1 : u2 + 1]))
            up_steps = u2 - hi_idx

        dn_vol = 0.0
        dn_steps = 0
        if lo_idx > 0:
            d1 = lo_idx - 1
            d2 = max(0, lo_idx - 2)
            dn_vol = float(np.sum(bin_vol[d2 : d1 + 1]))
            dn_steps = lo_idx - d2

        if up_steps > 0 and (up_vol >= dn_vol or dn_steps == 0):
            hi_idx += up_steps
            acc_vol += up_vol
        elif dn_steps > 0:
            lo_idx -= dn_steps
            acc_vol += dn_vol
        else:
            break

    val = float(edges[lo_idx])
    vah = float(edges[hi_idx + 1])
    poc = float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0)
    return vah, val, poc, vol_mode


def candle_confirms(direction, o, h, l, c, min_body_ratio=0.35, min_wick_ratio=0.35):
    rng = h - l
    if rng <= 0:
        return False
    body = abs(c - o)
    body_ratio = body / rng
    if direction == "SELL":
        upper_wick = h - max(o, c)
        return (c < o and body_ratio >= min_body_ratio) or (
            c <= o and (upper_wick / rng) >= min_wick_ratio
        )
    else:
        lower_wick = min(o, c) - l
        return (c > o and body_ratio >= min_body_ratio) or (
            c >= o and (lower_wick / rng) >= min_wick_ratio
        )


# ==============================================================================
# SECTOR A: GOLD FRVP 5-MINUTE INTRADAY BACKTESTER
# ==============================================================================
def simulate_5m_exits(df, entry_idx, direction, raw_entry, sl, max_bars=144):
    """
    Evaluates 3 intraday exit modes conservatively on 5m bars:
      - r_1p5:  Fixed 1:1.5R (Booming Bulls funded/beginner rule)
      - r_2p0:  Fixed 1:2.0R (Booming Bulls standard rule)
      - r_3p0_trail: 1:3.0R target with step-trail (at +1.5R -> SL to BE;
                     at +2.0R -> SL to +1.5R; at +2.5R -> SL to +2.0R)
    Deducts GOLD_SPREAD_PTS on entry; worst-case SL-first tie-break.
    """
    entry = raw_entry + GOLD_SPREAD_PTS if direction == "BUY" else raw_entry - GOLD_SPREAD_PTS
    risk = abs(entry - sl)
    if risk <= 0:
        return None

    # Fixed targets
    tp15 = entry + 1.5 * risk if direction == "BUY" else entry - 1.5 * risk
    tp20 = entry + 2.0 * risk if direction == "BUY" else entry - 2.0 * risk
    tp30 = entry + 3.0 * risk if direction == "BUY" else entry - 3.0 * risk

    r_1p5 = None
    r_2p0 = None
    r_3p0 = None
    trail_sl = sl
    exit_idx_2p0 = None
    exit_idx_3p0 = None

    end_i = min(len(df) - 1, entry_idx + max_bars)
    for j in range(entry_idx + 1, end_i + 1):
        row = df.iloc[j]
        hi, lo, cl = float(row["high"]), float(row["low"]), float(row["close"])
        dt_j = row["datetime"]

        # Force intraday flat before NY rollover (20:55 UTC)
        is_eod = (dt_j.hour == 20 and dt_j.minute >= 55) or (dt_j.hour >= 21)

        if direction == "BUY":
            # 1:1.5R
            if r_1p5 is None:
                if lo <= sl:
                    r_1p5 = -1.0
                elif hi >= tp15:
                    r_1p5 = 1.5
                elif is_eod:
                    r_1p5 = (cl - entry) / risk
            # 1:2.0R
            if r_2p0 is None:
                if lo <= sl:
                    r_2p0 = -1.0
                    exit_idx_2p0 = j
                elif hi >= tp20:
                    r_2p0 = 2.0
                    exit_idx_2p0 = j
                elif is_eod:
                    r_2p0 = (cl - entry) / risk
                    exit_idx_2p0 = j
            # 1:3.0R Step-Trail
            if r_3p0 is None:
                if lo <= trail_sl:
                    r_3p0 = (trail_sl - entry) / risk
                    exit_idx_3p0 = j
                elif hi >= tp30:
                    r_3p0 = 3.0
                    exit_idx_3p0 = j
                else:
                    fav_r = (hi - entry) / risk
                    if fav_r >= 2.5:
                        trail_sl = max(trail_sl, entry + 2.0 * risk)
                    elif fav_r >= 2.0:
                        trail_sl = max(trail_sl, entry + 1.5 * risk)
                    elif fav_r >= 1.5:
                        trail_sl = max(trail_sl, entry)
                    if is_eod:
                        r_3p0 = (cl - entry) / risk
                        exit_idx_3p0 = j
        else:
            # SELL
            if r_1p5 is None:
                if hi >= sl:
                    r_1p5 = -1.0
                elif lo <= tp15:
                    r_1p5 = 1.5
                elif is_eod:
                    r_1p5 = (entry - cl) / risk
            if r_2p0 is None:
                if hi >= sl:
                    r_2p0 = -1.0
                    exit_idx_2p0 = j
                elif lo <= tp20:
                    r_2p0 = 2.0
                    exit_idx_2p0 = j
                elif is_eod:
                    r_2p0 = (entry - cl) / risk
                    exit_idx_2p0 = j
            if r_3p0 is None:
                if hi >= trail_sl:
                    r_3p0 = (entry - trail_sl) / risk
                    exit_idx_3p0 = j
                elif lo <= tp30:
                    r_3p0 = 3.0
                    exit_idx_3p0 = j
                else:
                    fav_r = (entry - lo) / risk
                    if fav_r >= 2.5:
                        trail_sl = min(trail_sl, entry - 2.0 * risk)
                    elif fav_r >= 2.0:
                        trail_sl = min(trail_sl, entry - 1.5 * risk)
                    elif fav_r >= 1.5:
                        trail_sl = min(trail_sl, entry)
                    if is_eod:
                        r_3p0 = (entry - cl) / risk
                        exit_idx_3p0 = j

        if r_1p5 is not None and r_2p0 is not None and r_3p0 is not None:
            break

    # Close at final bar if loop exhausted
    last_cl = float(df.iloc[end_i]["close"])
    mtm_r = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    if r_1p5 is None:
        r_1p5 = mtm_r
    if r_2p0 is None:
        r_2p0 = mtm_r
        exit_idx_2p0 = end_i
    if r_3p0 is None:
        r_3p0 = mtm_r
        exit_idx_3p0 = end_i

    hold_hrs = round(((exit_idx_3p0 - entry_idx) * 5.0) / 60.0, 2)
    return {
        "r_1p5": round(float(r_1p5), 3),
        "r_2p0": round(float(r_2p0), 3),
        "r_3p0_trail": round(float(r_3p0), 3),
        "exit_idx": exit_idx_3p0,
        "hold_hrs": hold_hrs,
        "risk_pts": round(float(risk), 3),
    }


def run_sector_5m(df_5m, month_str, m_start, m_end):
    """
    Sector A: Booming Bulls 5m Gold FRVP Intraday Engine.
    Profile: Prev Trading Day 00:00 UTC -> Current Day 10:30 UTC (4:00 PM IST).
    Trade window: 10:30 UTC -> 20:30 UTC. Max 2 trades/day, stop after 1 win.
    """
    if df_5m.empty or len(df_5m) < 200:
        return [], "none"

    df = add_atr_and_ema(df_5m)
    df["date"] = df["datetime"].dt.date
    unique_dates = sorted(df["date"].unique())
    trades = []
    detected_vol_mode = "none"

    for d_idx in range(1, len(unique_dates)):
        cur_date = unique_dates[d_idx]
        prev_date = unique_dates[d_idx - 1]

        # Only test trading days strictly inside the target month
        day_dt = datetime(cur_date.year, cur_date.month, cur_date.day, tzinfo=timezone.utc)
        if not (m_start <= day_dt <= m_end):
            continue

        # Profile slice: previous trading day open -> current day 10:30 UTC (4:00 PM IST)
        cutoff_dt = datetime(cur_date.year, cur_date.month, cur_date.day, 10, 30, 0, tzinfo=timezone.utc)
        eod_entry_cutoff = datetime(cur_date.year, cur_date.month, cur_date.day, 20, 0, 0, tzinfo=timezone.utc)
        prev_start = datetime(prev_date.year, prev_date.month, prev_date.day, 0, 0, 0, tzinfo=timezone.utc)

        prof_df = df[(df["datetime"] >= prev_start) & (df["datetime"] < cutoff_dt)]
        if len(prof_df) < 100:
            continue

        vah, val, poc, vmode = compute_frvp(
            prof_df["high"].values, prof_df["low"].values, prof_df["volume"].values
        )
        if vah is None:
            continue
        detected_vol_mode = vmode

        # Session bars after 10:30 UTC
        sess_indices = df.index[
            (df["datetime"] >= cutoff_dt) & (df["datetime"] <= eod_entry_cutoff)
        ].tolist()
        if not sess_indices:
            continue

        # Track whether price was already outside VAH/VAL at 10:30 or broke outside after
        saw_above_vah = False
        saw_below_val = False
        first_bar = df.iloc[sess_indices[0]]
        atr0 = float(first_bar["atr"])
        if np.isfinite(atr0) and atr0 > 0:
            if float(first_bar["open"]) > vah + 0.12 * atr0:
                saw_above_vah = True
            if float(first_bar["open"]) < val - 0.12 * atr0:
                saw_below_val = True

        daily_trades = 0
        won_today = False
        busy_until_idx = -1
        sweep_high = -1e9
        sweep_low = 1e9

        for idx in sess_indices:
            if daily_trades >= 2 or won_today:
                break
            if idx <= busy_until_idx:
                continue

            row = df.iloc[idx]
            o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
            atr = float(row["atr"])
            if not np.isfinite(atr) or atr <= 0:
                continue

            # Update sweep flags (true breakout beyond tolerance buffer)
            if h > vah + 0.12 * atr:
                saw_above_vah = True
                sweep_high = max(sweep_high, h)
            if l < val - 0.12 * atr:
                saw_below_val = True
                sweep_low = min(sweep_low, l)

            direction = None
            raw_sl = None

            # SELL trap-reclaim at VAH
            if (
                saw_above_vah
                and c <= vah + 0.05 * atr
                and c > val  # Don't enter if already crashed all the way to VAL
                and candle_confirms("SELL", o, h, l, c, 0.35, 0.35)
            ):
                direction = "SELL"
                local_hi = max(sweep_high, float(df.iloc[max(0, idx - 6) : idx + 1]["high"].max()))
                raw_sl = local_hi + 0.20 * atr

            # BUY trap-reclaim at VAL
            elif (
                saw_below_val
                and c >= val - 0.05 * atr
                and c < vah  # Don't enter if already spiked all the way to VAH
                and candle_confirms("BUY", o, h, l, c, 0.35, 0.35)
            ):
                direction = "BUY"
                local_lo = min(sweep_low, float(df.iloc[max(0, idx - 6) : idx + 1]["low"].min()))
                raw_sl = local_lo - 0.20 * atr

            if direction is None:
                continue

            # Video oversized-candle rule: 50% midpoint fallback if SL > 2.2 * ATR
            sl_dist = abs(raw_sl - c)
            if sl_dist > 2.2 * atr:
                mid_sl = (o + c) / 2.0 + (0.20 * atr if direction == "SELL" else -0.20 * atr)
                if abs(mid_sl - c) >= 0.8 * atr:
                    raw_sl = mid_sl
                    sl_dist = abs(raw_sl - c)

            # ATR bounds & Playbook 12% spread/SL cap
            if sl_dist < 0.6 * atr or sl_dist > 2.6 * atr:
                continue
            if (GOLD_SPREAD_PTS / sl_dist) > MAX_SPREAD_SL_RATIO:
                continue

            sim = simulate_5m_exits(df, idx, direction, c, raw_sl)
            if sim is None:
                continue

            daily_trades += 1
            busy_until_idx = sim["exit_idx"]
            # Reset sweep memory after trade so a 2nd attempt needs a fresh trap
            saw_above_vah = False
            saw_below_val = False
            sweep_high = -1e9
            sweep_low = 1e9

            if sim["r_3p0_trail"] > 0 or sim["r_2p0"] > 0:
                won_today = True

            trades.append(
                {
                    "month": month_str,
                    "sector": "FRVP_5M_INTRADAY",
                    "datetime_utc": row["datetime"].strftime("%Y-%m-%d %H:%M"),
                    "direction": direction,
                    "entry": round(c, 2),
                    "sl": round(raw_sl, 2),
                    "risk_pts": sim["risk_pts"],
                    "vah": round(vah, 2),
                    "val": round(val, 2),
                    "poc": round(poc, 2),
                    "r_1p5": sim["r_1p5"],
                    "r_2p0": sim["r_2p0"],
                    "r_primary": sim["r_3p0_trail"],
                    "hold_hrs": sim["hold_hrs"],
                }
            )

    return trades, detected_vol_mode


# ==============================================================================
# SECTOR B: GOLD FRVP 1-HOUR SWING BACKTESTER
# ==============================================================================
def build_4h_trend_map(df_1h):
    """
    Aggregates 1H bars into completed 4H bars (strictly zero lookahead:
    each 1H bar only sees the PREVIOUS closed 4H bar's EMA13, EMA55, ATR).
    """
    tmp = df_1h.set_index("datetime")
    df_4h = (
        tmp.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    if df_4h.empty:
        return pd.DataFrame()
    df_4h = add_atr_and_ema(df_4h)
    df_4h["ema13_slope"] = df_4h["ema13"] - df_4h["ema13"].shift(2)
    # Shift by 1 so at any 4H bucket we strictly read the LAST COMPLETED 4H bar
    df_4h_prev = df_4h[["ema13", "ema55", "atr", "ema13_slope"]].shift(1)
    return df_4h_prev


def simulate_1h_exits(df, entry_idx, direction, raw_entry, sl, max_bars=240):
    """
    Evaluates 3 swing exit modes conservatively on 1H bars (max hold 240H = ~2 weeks):
      - r_x1_2r:       Fixed 1:2.0R
      - r_x2_default:  Playbook Default -> Bank 50% at 1:2R, SL to BE,
                       trail remaining 50% on 1H EMA 13 close
      - r_x4_adaptive: Fast momentum (+1.5R within 5H) -> all-in 1H EMA 13 trail;
                       otherwise X2 Playbook Default
    """
    entry = raw_entry + GOLD_SPREAD_PTS if direction == "BUY" else raw_entry - GOLD_SPREAD_PTS
    risk = abs(entry - sl)
    if risk <= 0:
        return None

    tp15 = entry + 1.5 * risk if direction == "BUY" else entry - 1.5 * risk
    tp20 = entry + 2.0 * risk if direction == "BUY" else entry - 2.0 * risk

    # X1: Fixed 1:2R
    r_x1 = None
    # X2: 50% @ 1:2R + 13 EMA trail
    x2_banked = False
    x2_sl = sl
    r_x2 = None
    exit_idx_x2 = None
    # X4: Adaptive
    x4_fast_mode = False
    x4_banked = False
    x4_sl = sl
    r_x4 = None
    exit_idx_x4 = None

    end_i = min(len(df) - 1, entry_idx + max_bars)
    for j in range(entry_idx + 1, end_i + 1):
        row = df.iloc[j]
        hi, lo, cl, ema13 = (
            float(row["high"]),
            float(row["low"]),
            float(row["close"]),
            float(row["ema13"]),
        )
        bars_held = j - entry_idx

        if direction == "BUY":
            # --- X1 Fixed 1:2R ---
            if r_x1 is None:
                if lo <= sl:
                    r_x1 = -1.0
                elif hi >= tp20:
                    r_x1 = 2.0

            # --- X2 Playbook Default (50% @ 2R + 13 EMA trail) ---
            if r_x2 is None:
                if not x2_banked:
                    if lo <= x2_sl:
                        r_x2 = -1.0
                        exit_idx_x2 = j
                    elif hi >= tp20:
                        x2_banked = True
                        x2_sl = entry  # Move runner SL to breakeven
                else:
                    if lo <= x2_sl:
                        r_x2 = 0.5 * 2.0 + 0.5 * ((x2_sl - entry) / risk)
                        exit_idx_x2 = j
                    elif cl < ema13 and cl > entry:
                        r_x2 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk)
                        exit_idx_x2 = j

            # --- X4 Adaptive Trail ---
            if r_x4 is None:
                if not x4_fast_mode and not x4_banked:
                    if lo <= x4_sl:
                        r_x4 = -1.0
                        exit_idx_x4 = j
                    elif bars_held <= 5 and hi >= tp15:
                        x4_fast_mode = True
                        x4_sl = entry  # Lock BE on fast breakout
                    elif hi >= tp20:
                        x4_banked = True
                        x4_sl = entry
                elif x4_fast_mode:
                    if lo <= x4_sl:
                        r_x4 = (x4_sl - entry) / risk
                        exit_idx_x4 = j
                    elif cl < ema13 and cl > entry + 0.5 * risk:
                        r_x4 = (cl - entry) / risk
                        exit_idx_x4 = j
                else:
                    # Banked 50%, trailing runner
                    if lo <= x4_sl:
                        r_x4 = 0.5 * 2.0 + 0.5 * ((x4_sl - entry) / risk)
                        exit_idx_x4 = j
                    elif cl < ema13 and cl > entry:
                        r_x4 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk)
                        exit_idx_x4 = j
        else:
            # SELL
            if r_x1 is None:
                if hi >= sl:
                    r_x1 = -1.0
                elif lo <= tp20:
                    r_x1 = 2.0

            if r_x2 is None:
                if not x2_banked:
                    if hi >= x2_sl:
                        r_x2 = -1.0
                        exit_idx_x2 = j
                    elif lo <= tp20:
                        x2_banked = True
                        x2_sl = entry
                else:
                    if hi >= x2_sl:
                        r_x2 = 0.5 * 2.0 + 0.5 * ((entry - x2_sl) / risk)
                        exit_idx_x2 = j
                    elif cl > ema13 and cl < entry:
                        r_x2 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk)
                        exit_idx_x2 = j

            if r_x4 is None:
                if not x4_fast_mode and not x4_banked:
                    if hi >= x4_sl:
                        r_x4 = -1.0
                        exit_idx_x4 = j
                    elif bars_held <= 5 and lo <= tp15:
                        x4_fast_mode = True
                        x4_sl = entry
                    elif lo <= tp20:
                        x4_banked = True
                        x4_sl = entry
                elif x4_fast_mode:
                    if hi >= x4_sl:
                        r_x4 = (entry - x4_sl) / risk
                        exit_idx_x4 = j
                    elif cl > ema13 and cl < entry - 0.5 * risk:
                        r_x4 = (entry - cl) / risk
                        exit_idx_x4 = j
                else:
                    if hi >= x4_sl:
                        r_x4 = 0.5 * 2.0 + 0.5 * ((entry - x4_sl) / risk)
                        exit_idx_x4 = j
                    elif cl > ema13 and cl < entry:
                        r_x4 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk)
                        exit_idx_x4 = j

        if r_x1 is not None and r_x2 is not None and r_x4 is not None:
            break

    last_cl = float(df.iloc[end_i]["close"])
    mtm_r = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    if r_x1 is None:
        r_x1 = mtm_r
    if r_x2 is None:
        r_x2 = (0.5 * 2.0 + 0.5 * mtm_r) if x2_banked else mtm_r
        exit_idx_x2 = end_i
    if r_x4 is None:
        r_x4 = (0.5 * 2.0 + 0.5 * mtm_r) if x4_banked else mtm_r
        exit_idx_x4 = end_i

    hold_hrs = round(float(exit_idx_x4 - entry_idx), 1)
    return {
        "r_x1_2r": round(float(r_x1), 3),
        "r_x2_default": round(float(r_x2), 3),
        "r_x4_adaptive": round(float(r_x4), 3),
        "exit_idx": exit_idx_x4,
        "hold_hrs": hold_hrs,
        "risk_pts": round(float(risk), 3),
    }


def run_sector_1h(df_1h, month_str, m_start, m_end):
    """
    Sector B: Swing-Adapted 1H Gold FRVP Engine.
    Profile: Rolling 72H (3 trading days) Value Area strictly prior to bar i.
    Guardrails: 4H steep-trend block, NY rollover blackout, ATR tolerances,
                1 active Gold swing trade at a time.
    """
    if df_1h.empty or len(df_1h) < 120:
        return [], "none"

    df = add_atr_and_ema(df_1h)
    htf_4h = build_4h_trend_map(df)
    trades = []
    detected_vol_mode = "none"
    busy_until_idx = -1

    highs_arr = df["high"].values
    lows_arr = df["low"].values
    vols_arr = df["volume"].values

    for i in range(75, len(df) - 2):
        if i <= busy_until_idx:
            continue

        row = df.iloc[i]
        dt = row["datetime"]
        if not (m_start <= dt <= m_end):
            continue

        # Block NY rollover spread blackout (21:00 - 23:00 UTC)
        if dt.hour in (21, 22):
            continue

        atr = float(row["atr"])
        if not np.isfinite(atr) or atr <= 0:
            continue

        # Rolling 72H Value Area strictly from bars [i-72 : i] (zero lookahead)
        vah, val, poc, vmode = compute_frvp(
            highs_arr[i - 72 : i], lows_arr[i - 72 : i], vols_arr[i - 72 : i]
        )
        if vah is None:
            continue
        detected_vol_mode = vmode

        # Skip compressed dead ranges where VA is thinner than 1.5 * ATR
        if (vah - val) < 1.5 * atr:
            continue

        # 4H Steep-Trend Guardrail (protects against macro Gold trend-day blowups)
        block_sell = False
        block_buy = False
        if not htf_4h.empty:
            bucket_4h = dt.floor("4h")
            if bucket_4h in htf_4h.index:
                hrow = htf_4h.loc[bucket_4h]
                h13, h55, hatr, hslope = (
                    hrow["ema13"],
                    hrow["ema55"],
                    hrow["atr"],
                    hrow["ema13_slope"],
                )
                if np.isfinite(h13) and np.isfinite(h55) and np.isfinite(hatr) and hatr > 0:
                    sep = (h13 - h55) / hatr
                    if sep > 1.2 and np.isfinite(hslope) and hslope > 0:
                        block_sell = True
                    elif sep < -1.2 and np.isfinite(hslope) and hslope < 0:
                        block_buy = True

        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        recent_hi = float(np.max(highs_arr[i - 5 : i + 1]))
        recent_lo = float(np.min(lows_arr[i - 5 : i + 1]))

        direction = None
        raw_sl = None

        # SELL trap-reclaim at 72H VAH
        if (
            not block_sell
            and recent_hi > vah + 0.15 * atr
            and c <= vah + 0.08 * atr
            and c > val + 0.30 * (vah - val)  # Ensure room left toward VAL
            and candle_confirms("SELL", o, h, l, c, 0.38, 0.35)
        ):
            direction = "SELL"
            raw_sl = recent_hi + 0.20 * atr

        # BUY trap-reclaim at 72H VAL
        elif (
            not block_buy
            and recent_lo < val - 0.15 * atr
            and c >= val - 0.08 * atr
            and c < vah - 0.30 * (vah - val)  # Ensure room left toward VAH
            and candle_confirms("BUY", o, h, l, c, 0.38, 0.35)
        ):
            direction = "BUY"
            raw_sl = recent_lo - 0.20 * atr

        if direction is None:
            continue

        sl_dist = abs(raw_sl - c)
        if sl_dist < 0.6 * atr or sl_dist > 3.0 * atr:
            continue
        if (GOLD_SPREAD_PTS / sl_dist) > MAX_SPREAD_SL_RATIO:
            continue

        sim = simulate_1h_exits(df, i, direction, c, raw_sl)
        if sim is None:
            continue

        busy_until_idx = sim["exit_idx"]
        trades.append(
            {
                "month": month_str,
                "sector": "FRVP_1H_SWING",
                "datetime_utc": dt.strftime("%Y-%m-%d %H:%M"),
                "direction": direction,
                "entry": round(c, 2),
                "sl": round(raw_sl, 2),
                "risk_pts": sim["risk_pts"],
                "vah": round(vah, 2),
                "val": round(val, 2),
                "poc": round(poc, 2),
                "r_x1_2r": sim["r_x1_2r"],
                "r_x2_default": sim["r_x2_default"],
                "r_primary": sim["r_x4_adaptive"],
                "hold_hrs": sim["hold_hrs"],
            }
        )

    return trades, detected_vol_mode


# ==============================================================================
# CSV STORAGE & HEAD-TO-HEAD COMPARISON REPORT
# ==============================================================================
def append_trades_csv(csv_path, new_trades, month_str):
    """Idempotently stores trades for month_str (replaces duplicates if re-run)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing["month"] != month_str]
    else:
        existing = pd.DataFrame()

    if new_trades:
        df_new = pd.DataFrame(new_trades)
        combined = pd.concat([existing, df_new], ignore_index=True) if not existing.empty else df_new
    else:
        combined = existing

    if not combined.empty:
        combined.to_csv(csv_path, index=False)
    return combined


def calc_metrics(df, r_col="r_primary", months_count=1):
    if df.empty or r_col not in df.columns:
        return {
            "trades": 0,
            "trades_per_month": 0.0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "net_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "avg_hold_hrs": 0.0,
            "gate_status": "PENDING_SAMPLE",
        }

    rs = pd.to_numeric(df[r_col], errors="coerce").dropna().values
    n = len(rs)
    if n == 0:
        return calc_metrics(pd.DataFrame(), r_col, months_count)

    wins = rs[rs > 0]
    losses = rs[rs < 0]
    gross_win = float(np.sum(wins))
    gross_loss = abs(float(np.sum(losses)))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (9.99 if gross_win > 0 else 0.0)
    net_r = round(float(np.sum(rs)), 2)
    exp_r = round(float(np.mean(rs)), 3)
    wr = round((len(wins) / n) * 100.0, 1)

    eq = np.cumsum(rs)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    dd = peak - eq
    max_dd = round(float(np.max(dd)) if len(dd) else 0.0, 2)
    avg_hold = round(float(pd.to_numeric(df["hold_hrs"], errors="coerce").mean()), 1)

    if n < GATE_MIN_TRADES:
        gate = "COLLECTING"
    elif exp_r >= GATE_MIN_EXPECTANCY and pf >= GATE_MIN_PF:
        gate = "PASS"
    elif exp_r >= 0.05:
        gate = "BORDERLINE"
    else:
        gate = "FAIL"

    return {
        "trades": int(n),
        "trades_per_month": round(n / max(1, months_count), 1),
        "win_rate_pct": wr,
        "expectancy_r": exp_r,
        "net_r": net_r,
        "profit_factor": pf,
        "max_dd_r": max_dd,
        "avg_hold_hrs": avg_hold,
        "gate_status": gate,
    }


def build_comparison_report(df_5m_all, df_1h_all, state):
    done_n = max(1, len(state["completed"]))

    # Evaluate all exit variants for both sectors
    m5_primary = calc_metrics(df_5m_all, "r_primary", done_n)
    m5_2r = calc_metrics(df_5m_all, "r_2p0", done_n)
    m5_1p5r = calc_metrics(df_5m_all, "r_1p5", done_n)

    m1_primary = calc_metrics(df_1h_all, "r_primary", done_n)
    m1_x2 = calc_metrics(df_1h_all, "r_x2_default", done_n)
    m1_2r = calc_metrics(df_1h_all, "r_x1_2r", done_n)

    # Pick best exit variant within each sector for fair head-to-head ranking
    best_5m_name, best_5m = max(
        [("3R_StepTrail", m5_primary), ("Fixed_2R", m5_2r), ("Fixed_1.5R", m5_1p5r)],
        key=lambda x: (x[1]["expectancy_r"], x[1]["net_r"]),
    )
    best_1h_name, best_1h = max(
        [("X4_Adaptive", m1_primary), ("X2_50pct_2R_Trail", m1_x2), ("Fixed_2R", m1_2r)],
        key=lambda x: (x[1]["expectancy_r"], x[1]["net_r"]),
    )

    # Automated leader verdict
    if best_1h["net_r"] > best_5m["net_r"] and best_1h["expectancy_r"] >= best_5m["expectancy_r"]:
        leader = f"1H SWING ({best_1h_name})"
    elif best_5m["net_r"] > best_1h["net_r"] and best_5m["expectancy_r"] >= best_1h["expectancy_r"]:
        leader = f"5M INTRADAY ({best_5m_name})"
    elif best_1h["expectancy_r"] > best_5m["expectancy_r"]:
        leader = f"1H SWING ({best_1h_name}) on Expectancy"
    elif best_5m["expectancy_r"] > best_1h["expectancy_r"]:
        leader = f"5M INTRADAY ({best_5m_name}) on Expectancy"
    else:
        leader = "TIE / COLLECTING DATA"

    report = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "months_completed": len(state["completed"]),
        "months_total": len(state["queue"]),
        "vol_mode": {
            "5m": state.get("vol_mode_5m", "unknown"),
            "1h": state.get("vol_mode_1h", "unknown"),
        },
        "sector_a_5m_intraday": {
            "best_exit": best_5m_name,
            "best_metrics": best_5m,
            "variants": {
                "3R_StepTrail": m5_primary,
                "Fixed_2R": m5_2r,
                "Fixed_1.5R": m5_1p5r,
            },
        },
        "sector_b_1h_swing": {
            "best_exit": best_1h_name,
            "best_metrics": best_1h,
            "variants": {
                "X4_Adaptive": m1_primary,
                "X2_50pct_2R_Trail": m1_x2,
                "Fixed_2R": m1_2r,
            },
        },
        "head_to_head_leader": leader,
    }

    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def format_telegram_report(month_str, new_5m, new_1h, report, state):
    ist_now = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    a = report["sector_a_5m_intraday"]["best_metrics"]
    a_exit = report["sector_a_5m_intraday"]["best_exit"]
    b = report["sector_b_1h_swing"]["best_metrics"]
    b_exit = report["sector_b_1h_swing"]["best_exit"]

    m5_net = round(sum(t["r_primary"] for t in new_5m), 2)
    m1_net = round(sum(t["r_primary"] for t in new_1h), 2)

    lines = [
        f"[FRVP LAB · HEAD-TO-HEAD] Month: {month_str} ({ist_now:%d-%b %H:%M} IST)",
        f"Progress: {len(state['completed'])}/{len(state['queue'])} months (Nov 2026 -> Jan 2025)",
        f"Month Trades -> 5m: {len(new_5m)} ({m5_net:+.2f}R) | 1H: {len(new_1h)} ({m1_net:+.2f}R)",
        "",
        f"SECTOR A · 5m INTRADAY (Best: {a_exit})",
        f"• Trades: {a['trades']} ({a['trades_per_month']}/mo) | WR: {a['win_rate_pct']}%",
        f"• Exp: {a['expectancy_r']:+.3f}R/trade | Net: {a['net_r']:+.2f}R",
        f"• PF: {a['profit_factor']} | MaxDD: -{a['max_dd_r']}R | Hold: {a['avg_hold_hrs']}h",
        f"• Gate (>=+0.15R, PF>=1.35): {a['gate_status']}",
        "",
        f"SECTOR B · 1H SWING (Best: {b_exit})",
        f"• Trades: {b['trades']} ({b['trades_per_month']}/mo) | WR: {b['win_rate_pct']}%",
        f"• Exp: {b['expectancy_r']:+.3f}R/trade | Net: {b['net_r']:+.2f}R",
        f"• PF: {b['profit_factor']} | MaxDD: -{b['max_dd_r']}R | Hold: {b['avg_hold_hrs']}h",
        f"• Gate (>=+0.15R, PF>=1.35): {b['gate_status']}",
        "",
        f"Current Leader: {report['head_to_head_leader']}",
    ]
    return "\n".join(lines)


# ==============================================================================
# MAIN RUNNER
# ==============================================================================
def main():
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] TWELVEDATA_API_KEY secret is not set.")
        sys.exit(1)

    state = load_state()
    pending = [m for m in state["queue"] if m not in state["completed"] and m not in state["skipped"]]
    if not pending:
        print("[FRVP LAB] All 23 months complete! No pending months left.")
        return

    month_str = pending[0]
    print(f"[FRVP LAB] Running Gold FRVP Dual-Sector for {month_str}...")

    df_5m, df_1h, m_start, m_end = fetch_month_data(month_str, api_key)

    if df_5m.empty and df_1h.empty:
        print(f"[FRVP LAB] No Twelve Data history available for {month_str}; marking skipped.")
        state["skipped"].append(month_str)
        state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        save_state(state)
        return

    new_5m, vmode_5m = run_sector_5m(df_5m, month_str, m_start, m_end)
    new_1h, vmode_1h = run_sector_1h(df_1h, month_str, m_start, m_end)

    if vmode_5m != "none":
        state["vol_mode_5m"] = vmode_5m
    if vmode_1h != "none":
        state["vol_mode_1h"] = vmode_1h

    df_5m_all = append_trades_csv(CSV_5M, new_5m, month_str)
    df_1h_all = append_trades_csv(CSV_1H, new_1h, month_str)

    state["completed"].append(month_str)
    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    save_state(state)

    report = build_comparison_report(df_5m_all, df_1h_all, state)
    msg = format_telegram_report(month_str, new_5m, new_1h, report, state)
    print("\n" + msg + "\n")
    send_telegram(msg)


if __name__ == "__main__":
    main()
