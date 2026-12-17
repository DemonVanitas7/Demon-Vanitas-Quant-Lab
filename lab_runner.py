import calendar
import html
import json
import os
import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from learner import build_learned_profiles
from strategy_core import WATCHLIST, detect_signals_at_bar, prepare_timeframes, simulate_trade_variants

IST_TZ = ZoneInfo("Asia/Kolkata")
STATE_PATH = "state/lab_state.json"
BACKTEST_CSV = "results/backtest_trades.csv"
FORWARD_CSV = "results/forward_2026-12.csv"
PROFILES_JSON = "results/learned_profiles.json"


def generate_month_queue() -> list[str]:
    """2026-11 down to 2025-01 (23 months)."""
    months = []
    y, m = 2026, 11
    while (y, m) >= (2025, 1):
        months.append(f"{y:04d}-{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return months


def load_state() -> dict:
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "month_queue": generate_month_queue(),
        "completed_months": [],
        "master_report_sent": False,
        "dec_report_sent": False,
        "last_forward_ts": {},
    }


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE_PATH), exist_ok=True)
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print(f"[TELEGRAM MISSING]\n{text}")
        return
    for chunk in [text[i : i + 3900] for i in range(0, len(text), 3900)]:
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"},
                timeout=20,
            )
            r.raise_for_status()
        except Exception as exc:
            print(f"[TELEGRAM ERROR] {exc}")


def fetch_td_range(symbol: str, start_date: str | None = None, end_date: str | None = None, outputsize: int = 1600) -> pd.DataFrame | None:
    api_key = os.getenv("TWELVEDATA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TWELVEDATA_API_KEY secret is missing.")

    params = {
        "symbol": symbol,
        "interval": "1h",
        "timezone": "UTC",
        "outputsize": outputsize,
        "apikey": api_key,
    }
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date

    for attempt in range(2):
        try:
            resp = requests.get("https://api.twelvedata.com/time_series", params=params, timeout=25)
            data = resp.json()
            if data.get("code") == 429 and attempt == 0:
                print(f"[TD 429] Waiting 62s for {symbol}...")
                time.sleep(62)
                continue
            if "values" not in data:
                print(f"[TD SKIP {symbol}] {data.get('message', data)}")
                return None

            df = pd.DataFrame(data["values"]).iloc[::-1].reset_index(drop=True)
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(float)
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0
            return df.set_index("datetime")
        except Exception as exc:
            print(f"[TD ERROR {symbol}] {exc}")
            return None
    return None


def run_month_backtest(ym: str) -> list[dict]:
    y, m = map(int, ym.split("-"))
    last_day = calendar.monthrange(y, m)[1]
    month_start = pd.Timestamp(f"{y:04d}-{m:02d}-01 00:00:00", tz="UTC")
    month_end = pd.Timestamp(f"{y:04d}-{m:02d}-{last_day:02d} 23:59:59", tz="UTC")
    fetch_start = (month_start - pd.Timedelta(days=25)).strftime("%Y-%m-%d 00:00:00")
    fetch_end = (month_end + pd.Timedelta(days=7)).strftime("%Y-%m-%d 23:59:59")

    all_rows = []
    for sym in WATCHLIST:
        df_raw = fetch_td_range(sym, start_date=fetch_start, end_date=fetch_end, outputsize=2000)
        time.sleep(8.2)
        if df_raw is None or len(df_raw) < 120:
            continue

        df_1h, df_4h, df_d1 = prepare_timeframes(df_raw)
        for i in range(70, len(df_1h) - 2):
            ts = df_1h.index[i]
            if not (month_start <= ts <= month_end):
                continue
            sigs = detect_signals_at_bar(sym, df_1h, df_4h, df_d1, i)
            for sig in sigs:
                variants = simulate_trade_variants(sig, df_1h, i)
                for v in variants:
                    v["month"] = ym
                    all_rows.append(v)

    return all_rows


def update_december_forward(state: dict) -> int:
    """Logs live December 2026 signals & outcomes into results/forward_2026-12.csv."""
    dec_start = pd.Timestamp("2026-12-01 00:00:00", tz="UTC")
    dec_end = pd.Timestamp("2026-12-31 23:59:59", tz="UTC")
    new_rows = []

    for sym in WATCHLIST:
        df_raw = fetch_td_range(sym, outputsize=700)
        time.sleep(8.2)
        if df_raw is None or len(df_raw) < 120:
            continue

        df_1h, df_4h, df_d1 = prepare_timeframes(df_raw)
        last_seen = state["last_forward_ts"].get(sym)
        last_seen_ts = pd.Timestamp(last_seen) if last_seen else dec_start

        for i in range(70, len(df_1h) - 2):
            ts = df_1h.index[i]
            if not (dec_start <= ts <= dec_end) or ts <= last_seen_ts:
                continue
            sigs = detect_signals_at_bar(sym, df_1h, df_4h, df_d1, i)
            for sig in sigs:
                variants = simulate_trade_variants(sig, df_1h, i)
                for v in variants:
                    v["month"] = "2026-12"
                    new_rows.append(v)

        state["last_forward_ts"][sym] = str(df_1h.index[-2])

    if new_rows:
        os.makedirs("results", exist_ok=True)
        df_new = pd.DataFrame(new_rows)
        if os.path.exists(FORWARD_CSV):
            df_old = pd.read_csv(FORWARD_CSV)
            df_all = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
                subset=["symbol", "strategy", "signal_ts", "entry_type"]
            )
        else:
            df_all = df_new
        df_all.to_csv(FORWARD_CSV, index=False)

    return len(new_rows)


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    now_ist = now_utc.astimezone(IST_TZ)
    state = load_state()

    if state["month_queue"]:
        ym = state["month_queue"].pop(0)
        print(f"[BACKTEST] Running {ym}...")
        rows = run_month_backtest(ym)

        os.makedirs("results", exist_ok=True)
        if rows:
            df_m = pd.DataFrame(rows)
            if os.path.exists(BACKTEST_CSV):
                df_prev = pd.read_csv(BACKTEST_CSV)
                df_all = pd.concat([df_prev, df_m], ignore_index=True)
            else:
                df_all = df_m
            df_all.to_csv(BACKTEST_CSV, index=False)

            e2 = df_m[df_m["entry_type"] == "E2_CONFIRMED"]
            n_trades = len(e2)
            exp_x4 = round(float(e2["x4_adaptive_r"].mean()), 2) if n_trades else 0.0
            tot_x4 = round(float(e2["x4_adaptive_r"].sum()), 2) if n_trades else 0.0
            wr = round(float((e2["x4_adaptive_r"] > 0).mean() * 100.0), 1) if n_trades else 0.0
            top_pair = e2.groupby("symbol")["x4_adaptive_r"].sum().idxmax() if n_trades else "N/A"
        else:
            n_trades, exp_x4, tot_x4, wr, top_pair = 0, 0.0, 0.0, 0.0, "N/A"

        state["completed_months"].append(ym)
        profiles = build_learned_profiles(BACKTEST_CSV, PROFILES_JSON)

        done_cnt = len(state["completed_months"])
        msg = (
            f"<b>[QUANT LAB · 5H] Month Complete: {html.escape(ym)}</b> ({now_ist.strftime('%d-%b %H:%M IST')})\n"
            f"Progress: <b>{done_cnt}/23 months</b> (Nov 2026 -> Jan 2025)\n"
            f"Confirmed (E2) Setups: <b>{n_trades}</b> | WR: <b>{wr}%</b>\n"
            f"Adaptive Trail (X4): <b>{exp_x4:+.2f}R/trade</b> (Net: <b>{tot_x4:+.2f}R</b>)\n"
            f"Top Pair: <b>{html.escape(str(top_pair))}</b> | Profiles learned: <b>{len(profiles)}/6</b>"
        )
        send_telegram(msg)

    if not state["month_queue"] and not state["master_report_sent"]:
        profiles = build_learned_profiles(BACKTEST_CSV, PROFILES_JSON)
        lines = ["<b>[QUANT LAB] MASTER 23-MONTH REPORT (Jan 2025 - Nov 2026)</b>"]
        for sym, strats in profiles.items():
            for strat, info in strats.items():
                lines.append(
                    f"• <b>{sym} ({strat})</b>: {info['best_entry']} + {info['best_exit']} | "
                    f"E[R]={info['expectancy_r']:+.2f}R (WR {info['win_rate_pct']}%, n={info['sample_trades']}) | "
                    f"React: {info['best_reaction_tag']}"
                )
        send_telegram("\n".join(lines))
        state["master_report_sent"] = True

    if now_utc.year == 2026 and now_utc.month == 12:
        added = update_december_forward(state)
        print(f"[FORWARD DEC 2026] Logged {added} new variant rows.")

    if (now_utc.year >= 2027) and not state["dec_report_sent"] and os.path.exists(FORWARD_CSV):
        df_dec = pd.read_csv(FORWARD_CSV)
        e2 = df_dec[df_dec["entry_type"] == "E2_CONFIRMED"]
        n_dec = len(e2)
        exp_dec = round(float(e2["x4_adaptive_r"].mean()), 2) if n_dec else 0.0
        tot_dec = round(float(e2["x4_adaptive_r"].sum()), 2) if n_dec else 0.0
        wr_dec = round(float((e2["x4_adaptive_r"] > 0).mean() * 100.0), 1) if n_dec else 0.0
        send_telegram(
            f"<b>[QUANT LAB] DECEMBER 2026 FORWARD-TEST SCORECARD</b>\n"
            f"Confirmed Setups: <b>{n_dec}</b> | WR: <b>{wr_dec}%</b>\n"
            f"Adaptive Trail (X4): <b>{exp_dec:+.2f}R/trade</b> (Net: <b>{tot_dec:+.2f}R</b>)\n"
            f"Ready to promote winning <code>results/learned_profiles.json</code> to Repo 1!"
        )
        state["dec_report_sent"] = True

    save_state(state)


if __name__ == "__main__":
    main()