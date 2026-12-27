#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — 2-Box ICT Tournament Leaderboard & Promotion Gatekeeper
=================================================================================
Reads results/tournament_trades.csv + state/tournament_state.json and produces:
  - results/tournament_summary.json    (structured metrics & promotion verdict)
  - results/tournament_leaderboard.md  (clean comparison table & pair matrix)
  - Compact Telegram update to @Demon_Vanitas7 (under 4000 chars)

Strict Promotion Gate (must pass ALL criteria vs BOX0_BASE_SMC on 23/23 months):
  1. Sample Size    : >= 30 trades (statistical reliability floor)
  2. Net Expectancy : Strictly higher Net R/trade than Box 0 (after $5/lot comm)
  3. Profit Factor  : >= 1.35 AND >= Box 0 Profit Factor
  4. Drawdown Guard : Max Drawdown (R) <= Box 0 Max Drawdown (R) + 0.50R
  5. Live Freeze    : Even if PROMOTE_READY, stays parked until 20/20 live lock finishes!
"""

import os
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from tournament_core import BOX_LIST, TOURNAMENT_PAIRS, REF_ACCOUNT_USD, RISK_PCT_PER_TRADE

RESULTS_DIR = Path("results")
STATE_FILE = Path("state/tournament_state.json")
TRADES_CSV = RESULTS_DIR / "tournament_trades.csv"
SUMMARY_JSON = RESULTS_DIR / "tournament_summary.json"
LEADERBOARD_MD = RESULTS_DIR / "tournament_leaderboard.md"

MIN_PROMOTION_TRADES = 30
MIN_PROMOTION_PF = 1.35


def compute_box_metrics(df_box, months_done):
    if df_box is None or df_box.empty:
        return {
            "trades": 0,
            "trades_per_mo": 0.0,
            "wr_pct": 0.0,
            "exp_r_gross": 0.0,
            "exp_r_net": 0.0,
            "net_r": 0.0,
            "net_usd": 0.0,
            "total_comm_usd": 0.0,
            "pf": 0.0,
            "max_dd_r": 0.0,
            "max_dd_pct": 0.0,
            "avg_hold_hrs": 0.0,
            "x2_net_r": 0.0,
        }

    r_net = pd.to_numeric(df_box["r_method_a_net"], errors="coerce").dropna().values
    r_gross = pd.to_numeric(df_box["r_method_a_gross"], errors="coerce").dropna().values
    r_x2 = pd.to_numeric(df_box["r_x2_net"], errors="coerce").dropna().values
    usd = pd.to_numeric(df_box["net_usd"], errors="coerce").dropna().values
    comm = pd.to_numeric(df_box["comm_usd"], errors="coerce").dropna().values
    hold = pd.to_numeric(df_box["hold_hrs"], errors="coerce").dropna().values

    n = len(r_net)
    wins = r_net[r_net > 0]
    losses = r_net[r_net < 0]
    gw = float(np.sum(wins))
    gl = abs(float(np.sum(losses)))
    pf = round(gw / gl, 2) if gl > 0 else (9.99 if gw > 0 else 0.0)

    eq = np.cumsum(r_net)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd_r = round(float(np.max(peak - eq)) if len(eq) else 0.0, 2)
    max_dd_pct = round(max_dd_r * RISK_PCT_PER_TRADE * 100.0, 2)

    m_div = max(1, int(months_done))
    return {
        "trades": int(n),
        "trades_per_mo": round(n / m_div, 2),
        "wr_pct": round((len(wins) / n) * 100.0, 1) if n else 0.0,
        "exp_r_gross": round(float(np.mean(r_gross)), 3) if len(r_gross) else 0.0,
        "exp_r_net": round(float(np.mean(r_net)), 3) if n else 0.0,
        "net_r": round(float(np.sum(r_net)), 2) if n else 0.0,
        "net_usd": round(float(np.sum(usd)), 2) if len(usd) else 0.0,
        "total_comm_usd": round(float(np.sum(comm)), 2) if len(comm) else 0.0,
        "pf": pf,
        "max_dd_r": max_dd_r,
        "max_dd_pct": max_dd_pct,
        "avg_hold_hrs": round(float(np.mean(hold)), 1) if len(hold) else 0.0,
        "x2_net_r": round(float(np.sum(r_x2)), 2) if len(r_x2) else 0.0,
    }


def evaluate_promotion(box_name, metrics, base_metrics, completed_months, total_months):
    if box_name == "BOX0_BASE_SMC":
        return "CONTROL_BASELINE", "Active Repo 2 SMC reference benchmark."

    if completed_months < total_months:
        return "COLLECTING", f"Progress {completed_months}/{total_months} months; hold judgment until full dataset finishes."

    reasons = []
    if metrics["trades"] < MIN_PROMOTION_TRADES:
        reasons.append(f"low sample ({metrics['trades']} < {MIN_PROMOTION_TRADES})")
    if metrics["exp_r_net"] <= base_metrics["exp_r_net"]:
        reasons.append(f"exp {metrics['exp_r_net']:+.3f}R <= base {base_metrics['exp_r_net']:+.3f}R")
    if metrics["pf"] < max(MIN_PROMOTION_PF, base_metrics["pf"]):
        reasons.append(f"PF {metrics['pf']:.2f} < gate {max(MIN_PROMOTION_PF, base_metrics['pf']):.2f}")
    if metrics["max_dd_r"] > base_metrics["max_dd_r"] + 0.50:
        reasons.append(f"DD {metrics['max_dd_r']:.2f}R > base+0.5R ({base_metrics['max_dd_r'] + 0.50:.2f}R)")

    if reasons:
        return "REJECT_KEEP_BASE", "Failed gate: " + "; ".join(reasons)

    return (
        "CANDIDATE_WINNER_POST_20",
        "Beat Box 0 on net expectancy, PF & DD! Park until 20/20 live lock finishes before promoting.",
    )


def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[TG SKIP] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3950], "disable_web_page_preview": True},
            timeout=20,
        )
        print(f"[TG STATUS] {r.status_code}")
    except Exception as e:
        print(f"[TG WARN] {e}")


def build_reports():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ist_now = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST")

    completed_months = 0
    total_months = 23
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                st = json.load(f)
            completed_months = len(st.get("completed", []))
            total_months = max(1, len(st.get("queue", [])) or 23)
        except Exception:
            pass

    if TRADES_CSV.exists():
        df = pd.read_csv(TRADES_CSV)
    else:
        df = pd.DataFrame(columns=["box", "month", "symbol", "r_method_a_net", "r_method_a_gross", "r_x2_net", "net_usd", "comm_usd", "hold_hrs"])

    box_results = {}
    for box_name in BOX_LIST:
        sub = df[df["box"] == box_name] if not df.empty else df
        box_results[box_name] = compute_box_metrics(sub, max(1, completed_months))

    base_m = box_results["BOX0_BASE_SMC"]
    verdicts = {}
    for box_name in BOX_LIST:
        status, note = evaluate_promotion(box_name, box_results[box_name], base_m, completed_months, total_months)
        verdicts[box_name] = {"status": status, "note": note}

    # Pair-by-pair net R matrix
    pair_matrix = {}
    for sym in TOURNAMENT_PAIRS:
        pair_matrix[sym] = {}
        for box_name in BOX_LIST:
            sub = df[(df["box"] == box_name) & (df["symbol"] == sym)] if not df.empty else df
            pair_matrix[sym][box_name] = compute_box_metrics(sub, max(1, completed_months))

    summary = {
        "updated_ist": ist_now,
        "progress_months": f"{completed_months}/{total_months}",
        "ref_account_usd": REF_ACCOUNT_USD,
        "risk_pct": RISK_PCT_PER_TRADE,
        "boxes": box_results,
        "verdicts": verdicts,
        "pairs": pair_matrix,
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Markdown Leaderboard
    md = [
        "# Demon Vanitas Quant Lab — 2-Box ICT Tournament Leaderboard",
        f"- **Updated:** {ist_now} | **Progress:** `{completed_months}/{total_months}` months | **Exit:** Method A (50% @ 2R + Structural Trail) | **Costs:** Live FTMO Spread + `$5/lot`",
        "",
        "## Overall Box Comparison",
        "| Box | Trades | /Mo | Win Rate | Net Exp (R) | Net R | Net USD ($10k) | Comm ($) | PF | Max DD | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for box_name in BOX_LIST:
        m = box_results[box_name]
        v = verdicts[box_name]["status"]
        md.append(
            f"| **{box_name}** | {m['trades']} | {m['trades_per_mo']:.2f} | {m['wr_pct']:.1f}% | "
            f"{m['exp_r_net']:+.3f}R | {m['net_r']:+.2f}R | ${m['net_usd']:+.2f} | ${m['total_comm_usd']:.2f} | "
            f"{m['pf']:.2f} | {m['max_dd_r']:.2f}R ({m['max_dd_pct']:.2f}%) | `{v}` |"
        )

    md.extend(["", "## Pair-by-Pair Net R Breakdown", "| Pair | BOX0 Base SMC | BOX1 Killzone | BOX2 Inducement |", "|---|---|---|---|"])
    for sym in TOURNAMENT_PAIRS:
        row_cells = []
        for box_name in BOX_LIST:
            pm = pair_matrix[sym][box_name]
            row_cells.append(f"{pm['net_r']:+.2f}R ({pm['trades']}t, WR {pm['wr_pct']:.0f}%)")
        md.append(f"| **{sym}** | {row_cells[0]} | {row_cells[1]} | {row_cells[2]} |")

    md.extend(["", "## Promotion Gate Notes"])
    for box_name in BOX_LIST:
        md.append(f"- **{box_name}** (`{verdicts[box_name]['status']}`): {verdicts[box_name]['note']}")

    with open(LEADERBOARD_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # Compact Telegram Scorecard
    tg_lines = [
        f"ICT 2-BOX TOURNAMENT ({completed_months}/{total_months} mos)",
        f"Updated: {ist_now} | Method A + $5/lot",
        "------------------------------------",
    ]
    for box_name in BOX_LIST:
        m = box_results[box_name]
        v = verdicts[box_name]["status"]
        tg_lines.append(
            f"{box_name}: {m['trades']}t ({m['trades_per_mo']:.1f}/m) | WR {m['wr_pct']:.0f}% | "
            f"Exp {m['exp_r_net']:+.2f}R | Net {m['net_r']:+.1f}R (${m['net_usd']:+.0f}) | PF {m['pf']:.2f} | DD {m['max_dd_r']:.1f}R [{v}]"
        )
    tg_lines.append("------------------------------------")
    tg_lines.append("Rule: Repo 3 & Repo 4 remain FROZEN through 20/20 live lock.")
    tg_msg = "\n".join(tg_lines)
    print(tg_msg)

    # Only ping Telegram when at least 1 month completed
    if completed_months > 0:
        send_telegram(tg_msg)


if __name__ == "__main__":
    build_reports()
