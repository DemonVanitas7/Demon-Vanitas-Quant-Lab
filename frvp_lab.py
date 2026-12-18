#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Upgraded Gold FRVP Dual-Sector Engine (v2 Fast)
=========================================================================
- Automatically resets old v1 FRVP state ONCE on upgrade (starts clean from 0/23).
- Runs 2 historical months per trigger (every 2H -> all 23 months done in < 24 hours!).
- Hard Daily API Shield: caps FRVP Lab to <= 90 credits/day UTC so Repo 1's
  reserved hourly quota is NEVER touched or restricted.
- Sector A: 5m Intraday (Booming Bulls Prev-Day Open -> 10:30 UTC / 4PM IST)
- Sector B: 1H Swing (Rolling 72H Value Area + 4H steep-trend block)
- Outputs isolated reports in results/frvp/frvp_comparison_report.json
  (auto-read by Repo 1 to unlock 1H Gold FRVP once Gate == PASS).
"""

import os
import sys
import time
import json
import calendar
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ENGINE_VERSION = "v2_frvp_fast"
MONTHS_PER_RUN = 2
MAX_DAILY_API_CALLS = 90        # 12 runs * 6 credits = 72/day max; leaves 728/day free
SYMBOL = "XAU/USD"
GOLD_SPREAD_PTS = 0.35
MAX_SPREAD_SL_RATIO = 0.12
FRVP_ROWS = 24
FRVP_VA_PCT = 0.70
API_SLEEP_SEC = 8.5

GATE_MIN_EXPECTANCY = 0.15
GATE_MIN_PF = 1.35
GATE_MIN_TRADES = 40

STATE_DIR = Path("state")
RESULTS_DIR = Path("results/frvp")
STATE_FILE = STATE_DIR / "frvp_state.json"
CSV_5M = RESULTS_DIR / "frvp_5m_trades.csv"
CSV_1H = RESULTS_DIR / "frvp_1h_trades.csv"
REPORT_JSON = RESULTS_DIR / "frvp_comparison_report.json"


def build_month_queue():
    months = []
    y, m = 2026, 11
    while (y, m) >= (2025, 1):
        months.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return months


def load_or_reset_state():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                st = json.load(f)
            if st.get("engine_version") == ENGINE_VERSION:
                if st.get("api_date_utc") != today_utc:
                    st["api_date_utc"] = today_utc
                    st["api_calls_today"] = 0
                return st, False
        except Exception:
            pass

    for p in [CSV_5M, CSV_1H, REPORT_JSON]:
        if p.exists():
            p.unlink()

    fresh = {
        "engine_version": ENGINE_VERSION,
        "queue": build_month_queue(),
        "completed": [],
        "skipped": [],
        "api_date_utc": today_utc,
        "api_calls_today": 0,
        "last_run_utc": None,
        "vol_mode_5m": "unknown",
        "vol_mode_1h": "unknown",
    }
    return fresh, True


def save_state(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[TG SKIP] Missing Telegram secrets")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:4000], "disable_web_page_preview": True},
            timeout=20,
        )
    except Exception as e:
        print(f"[TG WARN] {e}")


_last_api_ts = 0.0


def fetch_td_chunk(symbol, interval, start_dt, end_dt, api_key, state, retries=2):
    global _last_api_ts
    if state["api_calls_today"] >= MAX_DAILY_API_CALLS:
        print(f"[QUOTA SHIELD] Daily FRVP Lab cap ({MAX_DAILY_API_CALLS}) reached. Protecting Repo 1.")
        return pd.DataFrame(), True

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
        state["api_calls_today"] += 1

        try:
            resp = requests.get(url, params=params, timeout=30)
            data = resp.json()
        except Exception as e:
            print(f"[TD ERR] {symbol} {interval}: {e}")
            if attempt < retries:
                time.sleep(8)
                continue
            return pd.DataFrame(), False

        if resp.status_code == 429 or data.get("code") == 429:
            print(f"[TD 429] {symbol} {interval} sleeping 62s...")
            time.sleep(62)
            continue

        if data.get("status") != "ok" or "values" not in data:
            print(f"[TD SKIP] {symbol} {interval}: {data.get('message', 'no values')}")
            return pd.DataFrame(), False

        df = pd.DataFrame(data["values"])
        if df.empty:
            return pd.DataFrame(), False
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0

        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime")
        return df.drop_duplicates(subset=["datetime"]).reset_index(drop=True), False

    return pd.DataFrame(), False


def fetch_month_data(month_str, api_key, state):
    y, m = map(int, month_str.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    m_start = datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc)
    m_end = datetime(y, m, last_day, 23, 59, 59, tzinfo=timezone.utc)

    df5_a, cap1 = fetch_td_chunk(SYMBOL, "5min", m_start - timedelta(days=3), datetime(y, m, 16, 23, 55, 0, tzinfo=timezone.utc), api_key, state)
    if cap1:
        return pd.DataFrame(), pd.DataFrame(), m_start, m_end, True
    df5_b, cap2 = fetch_td_chunk(SYMBOL, "5min", datetime(y, m, 17, 0, 0, 0, tzinfo=timezone.utc), m_end + timedelta(days=1), api_key, state)
    if cap2:
        return pd.DataFrame(), pd.DataFrame(), m_start, m_end, True

    frames = [d for d in [df5_a, df5_b] if not d.empty]
    df_5m = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["datetime"]).sort_values("datetime").reset_index(drop=True) if frames else pd.DataFrame()

    df_1h, cap3 = fetch_td_chunk(SYMBOL, "1h", m_start - timedelta(days=14), m_end + timedelta(days=10), api_key, state)
    if cap3:
        return pd.DataFrame(), pd.DataFrame(), m_start, m_end, True

    return df_5m, df_1h, m_start, m_end, False


def add_atr_and_ema(df):
    df = df.copy()
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    return df


def compute_frvp(highs, lows, volumes, num_rows=FRVP_ROWS, va_pct=FRVP_VA_PCT):
    if len(highs) < 10:
        return None, None, None, "none"
    p_min, p_max = float(np.min(lows)), float(np.max(highs))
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
        weight = float(v) if has_vol else (1.0 + max(0.0, h - l) / max(step, 1e-9))
        bin_vol[b_lo : b_hi + 1] += (weight if weight > 0 else 1.0) / span

    total_vol = float(np.sum(bin_vol))
    if total_vol <= 0:
        return None, None, None, "none"

    poc_idx = int(np.argmax(bin_vol))
    target_vol = total_vol * va_pct
    lo_idx = hi_idx = poc_idx
    acc_vol = float(bin_vol[poc_idx])

    while acc_vol < target_vol and (lo_idx > 0 or hi_idx < num_rows - 1):
        up_vol, up_steps = 0.0, 0
        if hi_idx < num_rows - 1:
            u2 = min(num_rows - 1, hi_idx + 2)
            up_vol = float(np.sum(bin_vol[hi_idx + 1 : u2 + 1]))
            up_steps = u2 - hi_idx
        dn_vol, dn_steps = 0.0, 0
        if lo_idx > 0:
            d2 = max(0, lo_idx - 2)
            dn_vol = float(np.sum(bin_vol[d2 : lo_idx]))
            dn_steps = lo_idx - d2

        if up_steps > 0 and (up_vol >= dn_vol or dn_steps == 0):
            hi_idx += up_steps
            acc_vol += up_vol
        elif dn_steps > 0:
            lo_idx -= dn_steps
            acc_vol += dn_vol
        else:
            break

    return float(edges[hi_idx + 1]), float(edges[lo_idx]), float((edges[poc_idx] + edges[poc_idx + 1]) / 2.0), vol_mode


def candle_confirms(direction, o, h, l, c, min_body_ratio=0.35, min_wick_ratio=0.35):
    rng = h - l
    if rng <= 0:
        return False
    body_ratio = abs(c - o) / rng
    if direction == "SELL":
        return (c < o and body_ratio >= min_body_ratio) or (c <= o and ((h - max(o, c)) / rng) >= min_wick_ratio)
    return (c > o and body_ratio >= min_body_ratio) or (c >= o and ((min(o, c) - l) / rng) >= min_wick_ratio)


def simulate_5m_exits(df, entry_idx, direction, raw_entry, sl, max_bars=144):
    entry = raw_entry + GOLD_SPREAD_PTS if direction == "BUY" else raw_entry - GOLD_SPREAD_PTS
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    tp15 = entry + 1.5 * risk if direction == "BUY" else entry - 1.5 * risk
    tp20 = entry + 2.0 * risk if direction == "BUY" else entry - 2.0 * risk
    tp30 = entry + 3.0 * risk if direction == "BUY" else entry - 3.0 * risk

    r_1p5 = r_2p0 = r_3p0 = None
    trail_sl, exit_idx_3p0 = sl, None
    end_i = min(len(df) - 1, entry_idx + max_bars)

    for j in range(entry_idx + 1, end_i + 1):
        row = df.iloc[j]
        hi, lo, cl, dt_j = float(row["high"]), float(row["low"]), float(row["close"]), row["datetime"]
        is_eod = (dt_j.hour == 20 and dt_j.minute >= 55) or (dt_j.hour >= 21)

        if direction == "BUY":
            if r_1p5 is None:
                if lo <= sl: r_1p5 = -1.0
                elif hi >= tp15: r_1p5 = 1.5
                elif is_eod: r_1p5 = (cl - entry) / risk
            if r_2p0 is None:
                if lo <= sl: r_2p0 = -1.0
                elif hi >= tp20: r_2p0 = 2.0
                elif is_eod: r_2p0 = (cl - entry) / risk
            if r_3p0 is None:
                if lo <= trail_sl: r_3p0, exit_idx_3p0 = (trail_sl - entry) / risk, j
                elif hi >= tp30: r_3p0, exit_idx_3p0 = 3.0, j
                else:
                    fav = (hi - entry) / risk
                    if fav >= 2.5: trail_sl = max(trail_sl, entry + 2.0 * risk)
                    elif fav >= 2.0: trail_sl = max(trail_sl, entry + 1.5 * risk)
                    elif fav >= 1.5: trail_sl = max(trail_sl, entry)
                    if is_eod: r_3p0, exit_idx_3p0 = (cl - entry) / risk, j
        else:
            if r_1p5 is None:
                if hi >= sl: r_1p5 = -1.0
                elif lo <= tp15: r_1p5 = 1.5
                elif is_eod: r_1p5 = (entry - cl) / risk
            if r_2p0 is None:
                if hi >= sl: r_2p0 = -1.0
                elif lo <= tp20: r_2p0 = 2.0
                elif is_eod: r_2p0 = (entry - cl) / risk
            if r_3p0 is None:
                if hi >= trail_sl: r_3p0, exit_idx_3p0 = (entry - trail_sl) / risk, j
                elif lo <= tp30: r_3p0, exit_idx_3p0 = 3.0, j
                else:
                    fav = (entry - lo) / risk
                    if fav >= 2.5: trail_sl = min(trail_sl, entry - 2.0 * risk)
                    elif fav >= 2.0: trail_sl = min(trail_sl, entry - 1.5 * risk)
                    elif fav >= 1.5: trail_sl = min(trail_sl, entry)
                    if is_eod: r_3p0, exit_idx_3p0 = (entry - cl) / risk, j

        if r_1p5 is not None and r_2p0 is not None and r_3p0 is not None:
            break

    last_cl = float(df.iloc[end_i]["close"])
    mtm = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    r_1p5 = mtm if r_1p5 is None else r_1p5
    r_2p0 = mtm if r_2p0 is None else r_2p0
    if r_3p0 is None:
        r_3p0, exit_idx_3p0 = mtm, end_i

    return {
        "r_1p5": round(float(r_1p5), 3),
        "r_2p0": round(float(r_2p0), 3),
        "r_3p0_trail": round(float(r_3p0), 3),
        "exit_idx": int(exit_idx_3p0),
        "hold_hrs": round(((exit_idx_3p0 - entry_idx) * 5.0) / 60.0, 2),
        "risk_pts": round(float(risk), 3),
    }


def run_sector_5m(df_5m, month_str, m_start, m_end):
    if df_5m.empty or len(df_5m) < 200:
        return [], "none"
    df = add_atr_and_ema(df_5m)
    df["date"] = df["datetime"].dt.date
    unique_dates = sorted(df["date"].unique())
    trades, vmode_out = [], "none"

    for d_idx in range(1, len(unique_dates)):
        cur_date, prev_date = unique_dates[d_idx], unique_dates[d_idx - 1]
        day_dt = datetime(cur_date.year, cur_date.month, cur_date.day, tzinfo=timezone.utc)
        if not (m_start <= day_dt <= m_end):
            continue

        cutoff_dt = datetime(cur_date.year, cur_date.month, cur_date.day, 10, 30, 0, tzinfo=timezone.utc)
        eod_dt = datetime(cur_date.year, cur_date.month, cur_date.day, 20, 0, 0, tzinfo=timezone.utc)
        prev_start = datetime(prev_date.year, prev_date.month, prev_date.day, 0, 0, 0, tzinfo=timezone.utc)

        prof_df = df[(df["datetime"] >= prev_start) & (df["datetime"] < cutoff_dt)]
        if len(prof_df) < 100:
            continue

        vah, val, poc, vm = compute_frvp(prof_df["high"].values, prof_df["low"].values, prof_df["volume"].values)
        if vah is None:
            continue
        vmode_out = vm

        sess = df.index[(df["datetime"] >= cutoff_dt) & (df["datetime"] <= eod_dt)].tolist()
        if not sess:
            continue

        saw_above = saw_below = False
        first_bar = df.iloc[sess[0]]
        atr0 = float(first_bar["atr"])
        if np.isfinite(atr0) and atr0 > 0:
            if float(first_bar["open"]) > vah + 0.12 * atr0: saw_above = True
            if float(first_bar["open"]) < val - 0.12 * atr0: saw_below = True

        daily_trades, won_today, busy_until = 0, False, -1
        sweep_hi, sweep_lo = -1e9, 1e9

        for idx in sess:
            if daily_trades >= 2 or won_today:
                break
            if idx <= busy_until:
                continue
            row = df.iloc[idx]
            o, h, l, c, atr = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]), float(row["atr"])
            if not np.isfinite(atr) or atr <= 0:
                continue

            if h > vah + 0.12 * atr:
                saw_above = True
                sweep_hi = max(sweep_hi, h)
            if l < val - 0.12 * atr:
                saw_below = True
                sweep_lo = min(sweep_lo, l)

            direction = raw_sl = None
            if saw_above and c <= vah + 0.05 * atr and c > val and candle_confirms("SELL", o, h, l, c, 0.35, 0.35):
                direction = "SELL"
                raw_sl = max(sweep_hi, float(df.iloc[max(0, idx - 6) : idx + 1]["high"].max())) + 0.20 * atr
            elif saw_below and c >= val - 0.05 * atr and c < vah and candle_confirms("BUY", o, h, l, c, 0.35, 0.35):
                direction = "BUY"
                raw_sl = min(sweep_lo, float(df.iloc[max(0, idx - 6) : idx + 1]["low"].min())) - 0.20 * atr

            if not direction:
                continue

            sl_dist = abs(raw_sl - c)
            if sl_dist > 2.2 * atr:
                mid_sl = (o + c) / 2.0 + (0.20 * atr if direction == "SELL" else -0.20 * atr)
                if abs(mid_sl - c) >= 0.8 * atr:
                    raw_sl, sl_dist = mid_sl, abs(mid_sl - c)

            if sl_dist < 0.6 * atr or sl_dist > 2.6 * atr or (GOLD_SPREAD_PTS / sl_dist) > MAX_SPREAD_SL_RATIO:
                continue

            sim = simulate_5m_exits(df, idx, direction, c, raw_sl)
            if not sim:
                continue

            daily_trades += 1
            busy_until = sim["exit_idx"]
            saw_above = saw_below = False
            sweep_hi, sweep_lo = -1e9, 1e9
            if sim["r_3p0_trail"] > 0 or sim["r_2p0"] > 0:
                won_today = True

            trades.append({
                "month": month_str, "sector": "FRVP_5M_INTRADAY",
                "datetime_utc": row["datetime"].strftime("%Y-%m-%d %H:%M"),
                "direction": direction, "entry": round(c, 2), "sl": round(raw_sl, 2),
                "risk_pts": sim["risk_pts"], "vah": round(vah, 2), "val": round(val, 2), "poc": round(poc, 2),
                "r_1p5": sim["r_1p5"], "r_2p0": sim["r_2p0"], "r_primary": sim["r_3p0_trail"],
                "hold_hrs": sim["hold_hrs"],
            })

    return trades, vmode_out


def build_4h_trend_map(df_1h):
    tmp = df_1h.set_index("datetime")
    df_4h = tmp.resample("4h", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if df_4h.empty:
        return pd.DataFrame()
    df_4h = add_atr_and_ema(df_4h)
    df_4h["ema13_slope"] = df_4h["ema13"] - df_4h["ema13"].shift(2)
    return df_4h[["ema13", "ema55", "atr", "ema13_slope"]].shift(1)


def simulate_1h_exits(df, entry_idx, direction, raw_entry, sl, max_bars=240):
    entry = raw_entry + GOLD_SPREAD_PTS if direction == "BUY" else raw_entry - GOLD_SPREAD_PTS
    risk = abs(entry - sl)
    if risk <= 0:
        return None
    tp15 = entry + 1.5 * risk if direction == "BUY" else entry - 1.5 * risk
    tp20 = entry + 2.0 * risk if direction == "BUY" else entry - 2.0 * risk

    r_x1 = None
    x2_banked, x2_sl, r_x2, exit_x2 = False, sl, None, None
    x4_fast, x4_banked, x4_sl, r_x4, exit_x4 = False, False, sl, None, None
    end_i = min(len(df) - 1, entry_idx + max_bars)

    for j in range(entry_idx + 1, end_i + 1):
        row = df.iloc[j]
        hi, lo, cl, e13 = float(row["high"]), float(row["low"]), float(row["close"]), float(row["ema13"])
        held = j - entry_idx

        if direction == "BUY":
            if r_x1 is None:
                if lo <= sl: r_x1 = -1.0
                elif hi >= tp20: r_x1 = 2.0
            if r_x2 is None:
                if not x2_banked:
                    if lo <= x2_sl: r_x2, exit_x2 = -1.0, j
                    elif hi >= tp20: x2_banked, x2_sl = True, entry
                else:
                    if lo <= x2_sl: r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((x2_sl - entry) / risk), j
                    elif cl < e13 and cl > entry: r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk), j
            if r_x4 is None:
                if not x4_fast and not x4_banked:
                    if lo <= x4_sl: r_x4, exit_x4 = -1.0, j
                    elif held <= 5 and hi >= tp15: x4_fast, x4_sl = True, entry
                    elif hi >= tp20: x4_banked, x4_sl = True, entry
                elif x4_fast:
                    if lo <= x4_sl: r_x4, exit_x4 = (x4_sl - entry) / risk, j
                    elif cl < e13 and cl > entry + 0.5 * risk: r_x4, exit_x4 = (cl - entry) / risk, j
                else:
                    if lo <= x4_sl: r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((x4_sl - entry) / risk), j
                    elif cl < e13 and cl > entry: r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk), j
        else:
            if r_x1 is None:
                if hi >= sl: r_x1 = -1.0
                elif lo <= tp20: r_x1 = 2.0
            if r_x2 is None:
                if not x2_banked:
                    if hi >= x2_sl: r_x2, exit_x2 = -1.0, j
                    elif lo <= tp20: x2_banked, x2_sl = True, entry
                else:
                    if hi >= x2_sl: r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((entry - x2_sl) / risk), j
                    elif cl > e13 and cl < entry: r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk), j
            if r_x4 is None:
                if not x4_fast and not x4_banked:
                    if hi >= x4_sl: r_x4, exit_x4 = -1.0, j
                    elif held <= 5 and lo <= tp15: x4_fast, x4_sl = True, entry
                    elif lo <= tp20: x4_banked, x4_sl = True, entry
                elif x4_fast:
                    if hi >= x4_sl: r_x4, exit_x4 = (entry - x4_sl) / risk, j
                    elif cl > e13 and cl < entry - 0.5 * risk: r_x4, exit_x4 = (entry - cl) / risk, j
                else:
                    if hi >= x4_sl: r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((entry - x4_sl) / risk), j
                    elif cl > e13 and cl < entry: r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk), j

        if r_x1 is not None and r_x2 is not None and r_x4 is not None:
            break

    last_cl = float(df.iloc[end_i]["close"])
    mtm = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    r_x1 = mtm if r_x1 is None else r_x1
    if r_x2 is None: r_x2, exit_x2 = (0.5 * 2.0 + 0.5 * mtm) if x2_banked else mtm, end_i
    if r_x4 is None: r_x4, exit_x4 = (0.5 * 2.0 + 0.5 * mtm) if x4_banked else mtm, end_i

    return {
        "r_x1_2r": round(float(r_x1), 3),
        "r_x2_default": round(float(r_x2), 3),
        "r_x4_adaptive": round(float(r_x4), 3),
        "exit_idx": int(exit_x2),
        "hold_hrs": round(float(exit_x2 - entry_idx), 1),
        "risk_pts": round(float(risk), 3),
    }


def run_sector_1h(df_1h, month_str, m_start, m_end):
    if df_1h.empty or len(df_1h) < 120:
        return [], "none"
    df = add_atr_and_ema(df_1h)
    htf_4h = build_4h_trend_map(df)
    trades, vmode_out, busy_until = [], "none", -1
    highs_arr, lows_arr, vols_arr = df["high"].values, df["low"].values, df["volume"].values

    for i in range(75, len(df) - 2):
        if i <= busy_until:
            continue
        row = df.iloc[i]
        dt = row["datetime"]
        if not (m_start <= dt <= m_end) or dt.hour in (21, 22):
            continue
        atr = float(row["atr"])
        if not np.isfinite(atr) or atr <= 0:
            continue

        vah, val, poc, vm = compute_frvp(highs_arr[i - 72 : i], lows_arr[i - 72 : i], vols_arr[i - 72 : i])
        if vah is None or (vah - val) < 1.5 * atr:
            continue
        vmode_out = vm

        block_sell = block_buy = False
        if not htf_4h.empty:
            b4 = dt.floor("4h")
            if b4 in htf_4h.index:
                hrow = htf_4h.loc[b4]
                h13, h55, hatr, hslope = hrow["ema13"], hrow["ema55"], hrow["atr"], hrow["ema13_slope"]
                if np.isfinite(h13) and np.isfinite(h55) and np.isfinite(hatr) and hatr > 0:
                    sep = (h13 - h55) / hatr
                    if sep > 1.2 and np.isfinite(hslope) and hslope > 0: block_sell = True
                    elif sep < -1.2 and np.isfinite(hslope) and hslope < 0: block_buy = True

        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        recent_hi = float(np.max(highs_arr[i - 5 : i + 1]))
        recent_lo = float(np.min(lows_arr[i - 5 : i + 1]))

        direction = raw_sl = None
        if not block_sell and recent_hi > vah + 0.15 * atr and c <= vah + 0.08 * atr and c > val + 0.30 * (vah - val) and candle_confirms("SELL", o, h, l, c, 0.38, 0.35):
            direction, raw_sl = "SELL", recent_hi + 0.20 * atr
        elif not block_buy and recent_lo < val - 0.15 * atr and c >= val - 0.08 * atr and c < vah - 0.30 * (vah - val) and candle_confirms("BUY", o, h, l, c, 0.38, 0.35):
            direction, raw_sl = "BUY", recent_lo - 0.20 * atr

        if not direction:
            continue
        sl_dist = abs(raw_sl - c)
        if sl_dist < 0.6 * atr or sl_dist > 3.0 * atr or (GOLD_SPREAD_PTS / sl_dist) > MAX_SPREAD_SL_RATIO:
            continue

        sim = simulate_1h_exits(df, i, direction, c, raw_sl)
        if not sim:
            continue

        busy_until = sim["exit_idx"]
        trades.append({
            "month": month_str, "sector": "FRVP_1H_SWING",
            "datetime_utc": dt.strftime("%Y-%m-%d %H:%M"),
            "direction": direction, "entry": round(c, 2), "sl": round(raw_sl, 2),
            "risk_pts": sim["risk_pts"], "vah": round(vah, 2), "val": round(val, 2), "poc": round(poc, 2),
            "r_x1_2r": sim["r_x1_2r"], "r_x2_default": sim["r_x2_default"], "r_primary": sim["r_x4_adaptive"],
            "hold_hrs": sim["hold_hrs"],
        })

    return trades, vmode_out


def append_trades_csv(csv_path, new_trades, month_str):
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
        return {"trades": 0, "trades_per_month": 0.0, "win_rate_pct": 0.0, "expectancy_r": 0.0, "net_r": 0.0, "profit_factor": 0.0, "max_dd_r": 0.0, "avg_hold_hrs": 0.0, "gate_status": "PENDING_SAMPLE"}
    rs = pd.to_numeric(df[r_col], errors="coerce").dropna().values
    n = len(rs)
    if n == 0:
        return calc_metrics(pd.DataFrame(), r_col, months_count)
    wins, losses = rs[rs > 0], rs[rs < 0]
    gw, gl = float(np.sum(wins)), abs(float(np.sum(losses)))
    pf = round(gw / gl, 2) if gl > 0 else (9.99 if gw > 0 else 0.0)
    net_r, exp_r, wr = round(float(np.sum(rs)), 2), round(float(np.mean(rs)), 3), round((len(wins) / n) * 100.0, 1)
    eq = np.cumsum(rs)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = round(float(np.max(peak - eq)) if len(eq) else 0.0, 2)
    avg_hold = round(float(pd.to_numeric(df["hold_hrs"], errors="coerce").mean()), 1)
    gate = "COLLECTING" if n < GATE_MIN_TRADES else ("PASS" if (exp_r >= GATE_MIN_EXPECTANCY and pf >= GATE_MIN_PF) else ("BORDERLINE" if exp_r >= 0.05 else "FAIL"))
    return {"trades": int(n), "trades_per_month": round(n / max(1, months_count), 1), "win_rate_pct": wr, "expectancy_r": exp_r, "net_r": net_r, "profit_factor": pf, "max_dd_r": max_dd, "avg_hold_hrs": avg_hold, "gate_status": gate}


def build_comparison_report(df_5m_all, df_1h_all, state):
    done_n = max(1, len(state["completed"]))
    m5_p, m5_2, m5_15 = calc_metrics(df_5m_all, "r_primary", done_n), calc_metrics(df_5m_all, "r_2p0", done_n), calc_metrics(df_5m_all, "r_1p5", done_n)
    m1_p, m1_x2, m1_2 = calc_metrics(df_1h_all, "r_primary", done_n), calc_metrics(df_1h_all, "r_x2_default", done_n), calc_metrics(df_1h_all, "r_x1_2r", done_n)

    b5_n, b5 = max([("3R_StepTrail", m5_p), ("Fixed_2R", m5_2), ("Fixed_1.5R", m5_15)], key=lambda x: (x[1]["expectancy_r"], x[1]["net_r"]))
    b1_n, b1 = max([("X4_Adaptive", m1_p), ("X2_50pct_2R_Trail", m1_x2), ("Fixed_2R", m1_2)], key=lambda x: (x[1]["expectancy_r"], x[1]["net_r"]))

    if b1["expectancy_r"] > b5["expectancy_r"]:
        leader = f"1H SWING ({b1_n})"
    elif b5["expectancy_r"] > b1["expectancy_r"]:
        leader = f"5M INTRADAY ({b5_n})"
    else:
        leader = "TIE / COLLECTING"

    report = {
        "engine_version": ENGINE_VERSION,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "months_completed": len(state["completed"]),
        "months_total": len(state["queue"]),
        "vol_mode": {"5m": state.get("vol_mode_5m", "unknown"), "1h": state.get("vol_mode_1h", "unknown")},
        "sector_a_5m_intraday": {"best_exit": b5_n, "best_metrics": b5, "variants": {"3R_StepTrail": m5_p, "Fixed_2R": m5_2, "Fixed_1.5R": m5_15}},
        "sector_b_1h_swing": {"best_exit": b1_n, "best_metrics": b1, "variants": {"X4_Adaptive": m1_p, "X2_50pct_2R_Trail": m1_x2, "Fixed_2R": m1_2}},
        "head_to_head_leader": leader,
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] TWELVEDATA_API_KEY missing.")
        sys.exit(1)

    state, was_reset = load_or_reset_state()
    if was_reset:
        print("[RESET] Upgraded FRVP Lab to v2_frvp_fast — starting clean from 0/23!")

    pending = [m for m in state["queue"] if m not in state["completed"] and m not in state["skipped"]]
    if not pending:
        print("[FRVP LAB v2] All 23 months complete!")
        return

    done_this_run = []
    new_5m_all, new_1h_all = [], []
    df_5m_all = pd.read_csv(CSV_5M) if CSV_5M.exists() else pd.DataFrame()
    df_1h_all = pd.read_csv(CSV_1H) if CSV_1H.exists() else pd.DataFrame()

    for month_str in pending[:MONTHS_PER_RUN]:
        print(f"[FRVP LAB v2] Running {month_str}...")
        df_5m, df_1h, m_start, m_end, capped = fetch_month_data(month_str, api_key, state)
        if capped:
            break
        if df_5m.empty and df_1h.empty:
            state["skipped"].append(month_str)
            continue
        t5, vm5 = run_sector_5m(df_5m, month_str, m_start, m_end)
        t1, vm1 = run_sector_1h(df_1h, month_str, m_start, m_end)
        if vm5 != "none": state["vol_mode_5m"] = vm5
        if vm1 != "none": state["vol_mode_1h"] = vm1

        df_5m_all = append_trades_csv(CSV_5M, t5, month_str)
        df_1h_all = append_trades_csv(CSV_1H, t1, month_str)
        state["completed"].append(month_str)
        done_this_run.append(month_str)
        new_5m_all.extend(t5)
        new_1h_all.extend(t1)

    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    save_state(state)

    if not done_this_run:
        return

    report = build_comparison_report(df_5m_all, df_1h_all, state)
    ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    a, a_ex = report["sector_a_5m_intraday"]["best_metrics"], report["sector_a_5m_intraday"]["best_exit"]
    b, b_ex = report["sector_b_1h_swing"]["best_metrics"], report["sector_b_1h_swing"]["best_exit"]

    msg = "\n".join([
        f"[FRVP LAB v2 · FAST] Completed: {', '.join(done_this_run)} ({ist:%d-%b %H:%M} IST)",
        f"Progress: {len(state['completed'])}/{len(state['queue'])} months (Clean v2)",
        f"Batch Trades -> 5m: {len(new_5m_all)} | 1H: {len(new_1h_all)}",
        "",
        f"SECTOR A · 5m INTRADAY (Best: {a_ex})",
        f"• Trades: {a['trades']} ({a['trades_per_month']}/mo) | WR: {a['win_rate_pct']}% | Exp: {a['expectancy_r']:+.3f}R",
        f"• Net: {a['net_r']:+.2f}R | PF: {a['profit_factor']} | MaxDD: -{a['max_dd_r']}R | Gate: {a['gate_status']}",
        "",
        f"SECTOR B · 1H SWING (Best: {b_ex})",
        f"• Trades: {b['trades']} ({b['trades_per_month']}/mo) | WR: {b['win_rate_pct']}% | Exp: {b['expectancy_r']:+.3f}R",
        f"• Net: {b['net_r']:+.2f}R | PF: {b['profit_factor']} | MaxDD: -{b['max_dd_r']}R | Gate: {b['gate_status']}",
        "",
        f"Leader: {report['head_to_head_leader']} | API Today: {state['api_calls_today']}/{MAX_DAILY_API_CALLS}",
    ])
    print("\n" + msg + "\n")
    send_telegram(msg)


if __name__ == "__main__":
    main()
