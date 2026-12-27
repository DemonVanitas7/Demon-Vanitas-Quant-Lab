#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — 2-Box ICT Tournament Runner (v1)
==========================================================
- Fetches each (month, symbol) 1H OHLCV dataset ONCE via Twelve Data and runs
  all 3 competing boxes (BOX0_BASE_SMC, BOX1_KILLZONE, BOX2_INDUCEMENT) on that
  exact same DataFrame (5 API calls/month instead of 15!).
- Caches downloaded OHLCV locally in data/tournament_cache/ (optional reuse).
- Processes 2 historical months per trigger (23 months completes in ~12 runs).
- Hard Daily API Quota Shield: caps tournament to <= 220 credits/day UTC so
  Repo 3 live scanner quota is NEVER touched.
- Persists trades to results/tournament_trades.csv and state to
  state/tournament_state.json.
"""

import os
import sys
import time
import json
import calendar
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from tournament_core import (
    BOX_LIST,
    TOURNAMENT_PAIRS,
    run_all_boxes_on_dataframe,
)

ENGINE_VERSION = "v1_ict_2box_tournament"
MONTHS_PER_RUN = 2          # 2 months/run * 5 pairs = 10 API calls per trigger
MAX_DAILY_API_CALLS = 220   # Strict shield protecting Repo 3 live scanner
API_SLEEP_SEC = 8.5         # Under Twelve Data 8 credits/min limit
LOOKBACK_WARMUP_DAYS = 18   # Warmup bars before month start for 4H EMA55/swings
LOOKAHEAD_EXIT_DAYS = 14    # Post-month runway so late-month trades resolve cleanly

STATE_DIR = Path("state")
RESULTS_DIR = Path("results")
CACHE_DIR = Path("data/tournament_cache")
STATE_FILE = STATE_DIR / "tournament_state.json"
TRADES_CSV = RESULTS_DIR / "tournament_trades.csv"


def build_month_queue():
    """Exact same 23-month historical dataset as Repo 2 baseline (2025-01 -> 2026-11)."""
    months = []
    y, m = 2026, 11
    while (y, m) >= (2025, 1):
        months.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return months


def load_or_init_state():
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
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

    if TRADES_CSV.exists():
        TRADES_CSV.unlink()

    fresh = {
        "engine_version": ENGINE_VERSION,
        "pairs": TOURNAMENT_PAIRS,
        "boxes": BOX_LIST,
        "queue": build_month_queue(),
        "completed": [],
        "skipped": [],
        "api_date_utc": today_utc,
        "api_calls_today": 0,
        "last_run_utc": None,
    }
    return fresh, True


def save_state(state):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def month_bounds_utc(month_str):
    y, m = map(int, month_str.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    m_start = datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc)
    m_end = datetime(y, m, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return m_start, m_end


_last_ts = 0.0


def fetch_td_1h(symbol, month_str, start_dt, end_dt, api_key, state, retries=2):
    """Fetches 1H OHLCV with local CSV cache + strict Twelve Data quota shield."""
    global _last_ts
    safe_sym = symbol.replace("/", "_")
    cache_path = CACHE_DIR / f"{month_str}_{safe_sym}_1h.csv"

    if cache_path.exists():
        try:
            df_c = pd.read_csv(cache_path)
            df_c["datetime"] = pd.to_datetime(df_c["datetime"], utc=True)
            for col in ("open", "high", "low", "close", "volume"):
                df_c[col] = pd.to_numeric(df_c[col], errors="coerce").fillna(0.0)
            if len(df_c) >= 120:
                print(f"[CACHE HIT] {month_str} {symbol} ({len(df_c)} bars)")
                return df_c.sort_values("datetime").reset_index(drop=True), False
        except Exception:
            pass

    if state["api_calls_today"] >= MAX_DAILY_API_CALLS:
        print(f"[QUOTA SHIELD] Daily Tournament cap ({MAX_DAILY_API_CALLS}) hit. Protecting Repo 3.")
        return pd.DataFrame(), True

    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": "1h",
        "start_date": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "outputsize": 5000,
        "timezone": "UTC",
        "order": "ASC",
        "apikey": api_key,
    }

    for attempt in range(retries + 1):
        elapsed = time.time() - _last_ts
        if _last_ts > 0 and elapsed < API_SLEEP_SEC:
            time.sleep(API_SLEEP_SEC - elapsed)
        _last_ts = time.time()
        state["api_calls_today"] += 1

        try:
            r = requests.get(url, params=params, timeout=30)
            data = r.json()
        except Exception as e:
            print(f"[TD ERR] {symbol} ({month_str}): {e}")
            if attempt < retries:
                time.sleep(8)
                continue
            return pd.DataFrame(), False

        if r.status_code == 429 or data.get("code") == 429:
            print(f"[TD 429] {symbol} rate limit -> sleeping 62s...")
            time.sleep(62)
            continue

        if data.get("status") != "ok" or "values" not in data:
            print(f"[TD SKIP] {symbol} ({month_str}): {data.get('message', 'no data')}")
            return pd.DataFrame(), False

        df = pd.DataFrame(data["values"])
        if df.empty:
            return pd.DataFrame(), False

        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
        else:
            df["volume"] = 0.0

        df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True)
        try:
            df.to_csv(cache_path, index=False)
        except Exception as e:
            print(f"[CACHE WARN] {e}")
        return df, False

    return pd.DataFrame(), False


def append_trades(new_rows):
    if not new_rows:
        return
    df_new = pd.DataFrame(new_rows)
    if TRADES_CSV.exists():
        df_old = pd.read_csv(TRADES_CSV)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all = df_all.drop_duplicates(subset=["box", "month", "symbol", "datetime_utc", "direction"])
    else:
        df_all = df_new
    df_all = df_all.sort_values(["month", "symbol", "datetime_utc", "box"]).reset_index(drop=True)
    df_all.to_csv(TRADES_CSV, index=False)


def main():
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] TWELVEDATA_API_KEY secret missing.")
        sys.exit(1)

    state, is_reset = load_or_init_state()
    if is_reset:
        print("[INIT] Started clean 2-Box ICT Tournament state (0/23 months).")

    pending = [m for m in state["queue"] if m not in state["completed"] and m not in state["skipped"]]
    if not pending:
        print("[DONE] All 23/23 tournament months already completed.")
        state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        save_state(state)
        return

    batch = pending[:MONTHS_PER_RUN]
    print(f"[RUN] Processing {len(batch)} month(s): {batch} | Remaining after batch: {len(pending) - len(batch)}")

    quota_hit = False
    for month_str in batch:
        m_start, m_end = month_bounds_utc(month_str)
        fetch_start = m_start - timedelta(days=LOOKBACK_WARMUP_DAYS)
        fetch_end = m_end + timedelta(days=LOOKAHEAD_EXIT_DAYS)

        month_rows = []
        ok_pairs = 0
        for sym in TOURNAMENT_PAIRS:
            df_1h, hit_cap = fetch_td_1h(sym, month_str, fetch_start, fetch_end, api_key, state)
            if hit_cap:
                quota_hit = True
                break
            if df_1h.empty:
                continue
            ok_pairs += 1
            rows = run_all_boxes_on_dataframe(sym, df_1h, month_str, m_start, m_end)
            month_rows.extend(rows)

        if quota_hit:
            print(f"[STOP] Stopped cleanly before finishing {month_str} due to daily API cap.")
            break

        if ok_pairs > 0:
            append_trades(month_rows)
            state["completed"].append(month_str)
            print(f"[MONTH OK] {month_str}: {ok_pairs}/{len(TOURNAMENT_PAIRS)} pairs -> {len(month_rows)} total box trades")
        else:
            state["skipped"].append(month_str)
            print(f"[MONTH SKIP] {month_str}: no valid pair data returned.")

        save_state(state)

    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    save_state(state)
    print(
        f"[SUMMARY] Completed {len(state['completed'])}/{len(state['queue'])} months | "
        f"API calls today: {state['api_calls_today']}/{MAX_DAILY_API_CALLS}"
    )


if __name__ == "__main__":
    main()
