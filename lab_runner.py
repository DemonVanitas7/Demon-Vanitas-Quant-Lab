#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Fast Upgraded Runner (v2)
===================================================
- Automatically resets old v1 data ONCE on upgrade so collection starts clean from 0/23.
- Processes 2 historical months per trigger (every 2H -> finishes all 23 months in <24h!).
- Hard Daily API Shield: caps Repo 2 Main Lab to <= 260 credits/day UTC so Repo 1's
  reserved hourly quota (300 credits/day) is NEVER touched or restricted.
- Tracks live December 2026 forward validation in results/forward_2026-12.csv.
- Updates results/learned_profiles.json after every run for Repo 1 auto-sync.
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

from strategy_core import ASSET_SPECS, backtest_month_symbol
from learner import learn_profiles

ENGINE_VERSION = "v2_full_playbook"
MONTHS_PER_RUN = 2              # 2 months every 2H -> 23 months done in < 24 hours!
MAX_DAILY_API_CALLS = 260       # Hard cap leaving 540/day free for Repo 1 + FRVP Lab
API_SLEEP_SEC = 8.5             # Stays under Twelve Data 8 credits/min limit
FORWARD_COOLDOWN_HRS = 4        # Checks live Dec forward every 4H to save API credits

STATE_DIR = Path("state")
RESULTS_DIR = Path("results")
STATE_FILE = STATE_DIR / "lab_state.json"
BACKTEST_CSV = RESULTS_DIR / "backtest_trades.csv"
FORWARD_CSV = RESULTS_DIR / "forward_2026-12.csv"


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

    # Clean v2 reset from zero!
    for p in [BACKTEST_CSV, FORWARD_CSV, RESULTS_DIR / "learned_profiles.json"]:
        if p.exists():
            p.unlink()

    fresh = {
        "engine_version": ENGINE_VERSION,
        "queue": build_month_queue(),
        "completed": [],
        "skipped": [],
        "api_date_utc": today_utc,
        "api_calls_today": 0,
        "last_forward_utc": None,
        "last_run_utc": None,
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


_last_ts = 0.0


def fetch_td_1h(symbol, start_dt, end_dt, api_key, state, retries=2):
    global _last_ts
    if state["api_calls_today"] >= MAX_DAILY_API_CALLS:
        print(f"[QUOTA SHIELD] Daily Main Lab cap ({MAX_DAILY_API_CALLS}) reached. Preserving Repo 1 quota.")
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
            print(f"[TD ERR] {symbol}: {e}")
            if attempt < retries:
                time.sleep(8)
                continue
            return pd.DataFrame(), False

        if r.status_code == 429 or data.get("code") == 429:
            print(f"[TD 429] {symbol} rate limit -> sleeping 62s...")
            time.sleep(62)
            continue

        if data.get("status") != "ok" or "values" not in data:
            print(f"[TD SKIP] {symbol}: {data.get('message', 'no data')}")
            return pd.DataFrame(), False

        df = pd.DataFrame(data["values"])
        if df.empty:
            return pd.DataFrame(), False
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0

        return df.dropna(subset=["open", "high", "low", "close"]).sort_values("datetime").reset_index(drop=True), False

    return pd.DataFrame(), False


def append_csv(path, new_rows, month_str):
    if path.exists():
        existing = pd.read_csv(path)
        existing = existing[existing["month"] != month_str]
    else:
        existing = pd.DataFrame()
    if new_rows:
        df_new = pd.DataFrame(new_rows)
        combined = pd.concat([existing, df_new], ignore_index=True) if not existing.empty else df_new
    else:
        combined = existing
    if not combined.empty:
        combined.to_csv(path, index=False)
    return combined


def run_month(month_str, api_key, state):
    y, m = map(int, month_str.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    m_start = datetime(y, m, 1, 0, 0, 0, tzinfo=timezone.utc)
    m_end = datetime(y, m, last_day, 23, 59, 59, tzinfo=timezone.utc)
    fetch_start = m_start - timedelta(days=14)
    fetch_end = m_end + timedelta(days=10)

    month_trades = []
    any_data = False
    for sym in ASSET_SPECS.keys():
        df, capped = fetch_td_1h(sym, fetch_start, fetch_end, api_key, state)
        if capped:
            return None, True
        if not df.empty:
            any_data = True
            month_trades.extend(backtest_month_symbol(sym, df, month_str, m_start, m_end))
    return (month_trades if any_data else []), False


def should_run_forward(state):
    last_f = state.get("last_forward_utc")
    if not last_f:
        return True
    try:
        dt_last = datetime.strptime(last_f, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt_last) >= timedelta(hours=FORWARD_COOLDOWN_HRS)
    except Exception:
        return True


def main():
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        print("[ERROR] TWELVEDATA_API_KEY missing.")
        sys.exit(1)

    state, was_reset = load_or_reset_state()
    if was_reset:
        print("[RESET] Upgraded to v2_full_playbook — wiped v1 data and starting clean from 0/23!")

    pending = [m for m in state["queue"] if m not in state["completed"] and m not in state["skipped"]]
    months_done_this_run = []
    new_trades_this_run = []
    quota_hit = False

    for month_str in pending[:MONTHS_PER_RUN]:
        print(f"[QUANT LAB v2] Processing month {month_str}...")
        res, capped = run_month(month_str, api_key, state)
        if capped:
            quota_hit = True
            break
        append_csv(BACKTEST_CSV, res, month_str)
        state["completed"].append(month_str)
        months_done_this_run.append(month_str)
        new_trades_this_run.extend(res)

    # Periodic live Dec 2026 forward check (every 4H max to protect API budget)
    fwd_trades_n = 0
    if not quota_hit and should_run_forward(state):
        now_utc = datetime.now(timezone.utc)
        f_start = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
        fwd_rows = []
        for sym in ASSET_SPECS.keys():
            df, capped = fetch_td_1h(sym, f_start - timedelta(days=14), now_utc, api_key, state)
            if capped:
                break
            if not df.empty:
                fwd_rows.extend(backtest_month_symbol(sym, df, "2026-12", f_start, now_utc))
        if fwd_rows:
            append_csv(FORWARD_CSV, fwd_rows, "2026-12")
            fwd_trades_n = len(fwd_rows)
        state["last_forward_utc"] = now_utc.strftime("%Y-%m-%d %H:%M UTC")

    df_all = pd.read_csv(BACKTEST_CSV) if BACKTEST_CSV.exists() else pd.DataFrame()
    profiles = learn_profiles(df_all, months_done=len(state["completed"]))

    state["last_run_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    save_state(state)

    if not months_done_this_run and not was_reset:
        print(f"[QUANT LAB v2] Queue complete ({len(state['completed'])}/{len(state['queue'])}). Forward updated ({fwd_trades_n} trades).")
        return

    ist = datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)
    ov_x2 = profiles.get("overall", {}).get("X2_DEFAULT", {})
    ov_x4 = profiles.get("overall", {}).get("X4_ADAPTIVE", {})

    top_pair = "N/A"
    if profiles.get("pairs"):
        top_pair = max(profiles["pairs"].items(), key=lambda x: x[1]["metrics"]["net_r"])[0]

    lines = [
        f"[QUANT LAB v2 · FAST] Completed: {', '.join(months_done_this_run)} ({ist:%d-%b %H:%M} IST)",
        f"Progress: {len(state['completed'])}/{len(state['queue'])} months (Clean v2 Full Playbook)",
        f"New Playbook Setups: {len(new_trades_this_run)} | Total Logged: {ov_x2.get('trades', 0)}",
        "",
        f"X2 Default (50%@2R+Trail): WR {ov_x2.get('wr_pct', 0)}% | Exp {ov_x2.get('exp_r', 0):+.3f}R | Net {ov_x2.get('net_r', 0):+.2f}R | PF {ov_x2.get('pf', 0)}",
        f"X4 Adaptive (Open-Sky):    WR {ov_x4.get('wr_pct', 0)}% | Exp {ov_x4.get('exp_r', 0):+.3f}R | Net {ov_x4.get('net_r', 0):+.2f}R | PF {ov_x4.get('pf', 0)}",
        f"Top Pair: {top_pair} | Dec Forward: {fwd_trades_n} setups",
        f"API Shield Today: {state['api_calls_today']}/{MAX_DAILY_API_CALLS} (Repo 1 quota protected)",
    ]
    msg = "\n".join(lines)
    print("\n" + msg + "\n")
    send_telegram(msg)


if __name__ == "__main__":
    main()
