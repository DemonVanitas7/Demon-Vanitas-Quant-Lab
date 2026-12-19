#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Trade Grade Ledger, Lesson Engine & Telegram Reporter
==============================================================================
Reads results/backtest_trades.csv (and optional results/forward_2026-12.csv),
assigns every trade a grade (A+ / A / B / C), generates a "why + result + lesson"
post-mortem for each trade and grade bucket, persists everything to:
  - results/backtest_trades_graded.csv   (every trade + grade + why + outcome + lesson)
  - results/trade_lessons_ledger.json   (structured archive for later review)
  - results/trade_lessons_digest.md     (readable journal of lessons)
and posts a compact Telegram summary (keeping messages under 4000 chars).
"""

import os
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RESULTS_DIR = Path("results")
BACKTEST_CSV = RESULTS_DIR / "backtest_trades.csv"
FORWARD_CSV = RESULTS_DIR / "forward_2026-12.csv"
GRADED_CSV = RESULTS_DIR / "backtest_trades_graded.csv"
LEDGER_JSON = RESULTS_DIR / "trade_lessons_ledger.json"
DIGEST_MD = RESULTS_DIR / "trade_lessons_digest.md"
STATE_FILE = Path("state/lab_state.json")


def classify_grade(score):
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "C"
    if s >= 90:
        return "A+"
    if s >= 75:
        return "A"
    if s >= 65:
        return "B"
    return "C"


def pick_r_column(df):
    for col in ("r_x2", "r_x4", "r_primary", "r_multiple", "pnl_r"):
        if col in df.columns:
            return col
    return None


def build_why(row):
    parts = []
    for col in ("strategy", "direction", "tag", "note", "session", "regime"):
        if col in row and pd.notna(row[col]) and str(row[col]).strip():
            parts.append(f"{col}={str(row[col]).strip()}")
    if not parts:
        score = row.get("score", "N/A")
        parts.append(f"score={score}")
    return " | ".join(parts[:4])


def build_lesson(grade, r_val, row):
    strategy = str(row.get("strategy", "playbook")).upper()
    tag = str(row.get("tag", "")).upper()
    if pd.isna(r_val) or not np.isfinite(r_val):
        return "Outcome pending; wait for bar-close resolution before judging confluence."
    if r_val >= 2.0:
        if grade in ("A+", "A"):
            return f"High-grade {grade} execution paid off ({r_val:+.2f}R); banking partials at 1:2R protected gains while letting trend breathe."
        return f"Lower-grade {grade} won ({r_val:+.2f}R), but treat as variance—do not lower A/A+ discipline for {strategy}."
    if r_val > 0:
        return f"Modest green ({r_val:+.2f}R); verify opposing OB/liquidity clearance and trail rules before sizing up."
    if r_val == 0:
        return "Breakeven scratch (0.00R); confirm spread/slippage buffer and avoid moving stops prematurely."
    # Loss (r_val < 0)
    if grade in ("A+", "A"):
        if "EMA" in strategy or "EMA" in tag:
            return f"A/A+ {strategy} loss ({r_val:+.2f}R); check for chop flips, anti-chase extension, or red-folder news spike."
        if "FRVP" in strategy or "FRVP" in tag:
            return f"A/A+ FRVP loss ({r_val:+.2f}R); Gold wick swept beyond VAH/VAL—require stronger rejection close."
        return f"A/A+ SMC loss ({r_val:+.2f}R); audit HTF bias, FVG mitigation %, and opposing OB proximity."
    return f"Low-grade {grade} loss ({r_val:+.2f}R); confirms why {grade}-tier setups should stay watchlist-only or skipped live."


def bucket_stats(grp, col):
    arr = pd.to_numeric(grp[col], errors="coerce").dropna().values
    n = len(arr)
    if n == 0:
        return {"n": 0, "wr": 0.0, "exp": 0.0, "net": 0.0}
    wins = arr[arr > 0]
    return {
        "n": int(n),
        "wr": round((len(wins) / n) * 100.0, 1),
        "exp": round(float(np.mean(arr)), 3),
        "net": round(float(np.sum(arr)), 2),
    }


def enrich_dataframe(df, source_label):
    out = df.copy()
    out["source_dataset"] = source_label
    scores = pd.to_numeric(out["score"], errors="coerce") if "score" in out.columns else pd.Series(np.nan, index=out.index)
    out["score_num"] = scores
    out["grade"] = scores.apply(classify_grade)

    r_col = pick_r_column(out)
    if r_col:
        r_vals = pd.to_numeric(out[r_col], errors="coerce")
    else:
        r_col = "r_outcome"
        r_vals = pd.Series(np.nan, index=out.index)
    out["outcome_r"] = r_vals
    out["outcome_label"] = np.where(
        r_vals.isna(),
        "PENDING",
        np.where(r_vals > 0, "WIN", np.where(r_vals < 0, "LOSS", "BE")),
    )

    whys, lessons = [], []
    for _, row in out.iterrows():
        g = row["grade"]
        rv = row["outcome_r"]
        whys.append(build_why(row))
        lessons.append(build_lesson(g, rv, row))
    out["why_taken"] = whys
    out["result_summary"] = out.apply(
        lambda r: f"{r['outcome_label']} ({r['outcome_r']:+.2f}R)" if pd.notna(r["outcome_r"]) else "PENDING",
        axis=1,
    )
    out["lesson"] = lessons
    return out, r_col


def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[TG SKIP] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID.")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:4000], "disable_web_page_preview": True},
            timeout=20,
        )
        print(f"[TG] Status {r.status_code}")
    except Exception as e:
        print(f"[TG ERR] {e}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not BACKTEST_CSV.exists():
        print("[GRADE SKIP] results/backtest_trades.csv not found yet.")
        return

    raw_df = pd.read_csv(BACKTEST_CSV)
    if raw_df.empty:
        print("[GRADE SKIP] backtest_trades.csv is empty.")
        return

    graded_df, r_col = enrich_dataframe(raw_df, "backtest")

    # Quarantine EMA13/EMA_PULLBACK entries (EMA 13 is exit-only, never entry)
    _strat = graded_df.get("strategy", pd.Series("", index=graded_df.index)).astype(str).str.upper()
    _tag = graded_df.get("tag", pd.Series("", index=graded_df.index)).astype(str).str.upper()
    _ema13_mask = (
        _strat.isin({"EMA_PULLBACK", "EMA13_PULLBACK", "EMA_13_PULLBACK", "13EMA_RETEST"})
        | _tag.isin({"EMA_PULLBACK", "EMA13_PULLBACK", "EMA_13_PULLBACK", "13EMA_RETEST"})
        | (_strat.str.contains("13") & _strat.str.contains("EMA") & _strat.str.contains("PULLBACK|RETEST"))
    )
    rejected_ema13_df = graded_df[_ema13_mask].copy()
    graded_df = graded_df[~_ema13_mask].copy()
  
    forward_graded = pd.DataFrame()
    if FORWARD_CSV.exists():
        try:
            fwd_raw = pd.read_csv(FORWARD_CSV)
            if not fwd_raw.empty:
                forward_graded, _ = enrich_dataframe(fwd_raw, "forward_2026-12")
        except Exception as e:
            print(f"[FWD WARN] {e}")

    # Persist full graded CSV for later analysis
    graded_df.to_csv(GRADED_CSV, index=False)
    rejected_ema13_df.to_csv(RESULTS_DIR / "rejected_ema13_entries.csv", index=False)
  
    months_done = 0
    if STATE_FILE.exists():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            months_done = len(st.get("completed", []))
        except Exception:
            pass

    grades_order = ["A+", "A", "B", "C"]
    grade_summary = {}
    for g in grades_order:
        grp = graded_df[graded_df["grade"] == g]
        stats = bucket_stats(grp, "outcome_r")
        losses = grp[pd.to_numeric(grp["outcome_r"], errors="coerce") < 0]
        top_lesson = losses["lesson"].mode().iloc[0] if not losses.empty else (
            grp["lesson"].mode().iloc[0] if not grp.empty else "No trades yet."
        )
        grade_summary[g] = {**stats, "key_lesson": top_lesson}

    # Keep recent detailed trade journal entries (latest 150 + all A+/A losses)
    keep_cols = [c for c in ("month", "datetime", "bar_utc", "symbol", "strategy", "direction", "score_num", "grade", "result_summary", "why_taken", "lesson") if c in graded_df.columns]
    recent_records = graded_df[keep_cols].tail(150).to_dict(orient="records")
    hi_losses = graded_df[
        graded_df["grade"].isin(["A+", "A"]) & (pd.to_numeric(graded_df["outcome_r"], errors="coerce") < 0)
    ][keep_cols].tail(50).to_dict(orient="records")

    now_utc = datetime.now(timezone.utc)
    ist = now_utc + timedelta(hours=5, minutes=30)

    ledger_payload = {
        "updated_utc": now_utc.isoformat(),
        "updated_ist": ist.strftime("%Y-%m-%d %H:%M IST"),
        "months_completed": months_done,
        "total_backtest_trades": int(len(graded_df)),
        "total_forward_trades": int(len(forward_graded)),
        "r_basis": r_col,
        "grade_summary": grade_summary,
        "recent_trades_journal": recent_records,
        "priority_a_plus_a_losses": hi_losses,
    }
    LEDGER_JSON.write_text(json.dumps(ledger_payload, indent=2, default=str), encoding="utf-8")

    # Build Markdown lesson digest
    md_lines = [
        "# Demon Vanitas Quant Lab — Trade Grades & Lessons Digest",
        f"- Updated: {ist:%Y-%m-%d %H:%M} IST | Progress: {months_done}/23 months | Trades: {len(graded_df)} | Basis: `{r_col}`",
        "",
        "## Grade Breakdown",
        "| Grade | Trades | Win Rate | Expectancy | Net R | Key Lesson |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for g in grades_order:
        s = grade_summary[g]
        md_lines.append(f"| {g} | {s['n']} | {s['wr']}% | {s['exp']:+.3f}R | {s['net']:+.2f}R | {s['key_lesson']} |")

    md_lines.extend(["", "## Sample Recent Trades (Why + Result + Lesson)"])
    for rec in recent_records[-15:]:
        sym = rec.get("symbol", "PAIR")
        md_lines.append(
            f"- **[{rec.get('grade')}] {sym}** — {rec.get('result_summary')} | Why: {rec.get('why_taken')} | Lesson: {rec.get('lesson')}"
        )
    DIGEST_MD.write_text("\n".join(md_lines), encoding="utf-8")

    # Build Telegram message (concise, under 4000 chars)
    tg_lines = [
        f"[QUANT LAB v2 · GRADES & LESSONS] {ist:%d-%b %H:%M} IST",
        f"Progress: {months_done}/23 mo | Trades: {len(graded_df)} | Basis: {r_col}",
        "",
    ]
    for g in grades_order:
        s = grade_summary[g]
        if s["n"] == 0:
            tg_lines.append(f"• Grade {g}: 0 trades")
        else:
            tg_lines.append(f"• Grade {g}: {s['n']} | WR {s['wr']}% | Exp {s['exp']:+.3f}R | Net {s['net']:+.2f}R")

    # Show 3 latest individual graded trades with why + result + lesson
    tg_lines.append("\nRecent Trade Post-Mortems:")
    for rec in recent_records[-3:]:
        sym = rec.get("symbol", "PAIR")
        strat = rec.get("strategy", "")
        tg_lines.append(
            f"- [{rec.get('grade')}] {sym} {strat} -> {rec.get('result_summary')}\n"
            f"  Why: {str(rec.get('why_taken', ''))[:95]}\n"
            f"  Lesson: {str(rec.get('lesson', ''))[:110]}"
        )

    tg_lines.append("\nSaved: results/backtest_trades_graded.csv, trade_lessons_ledger.json, trade_lessons_digest.md")
    msg = "\n".join(tg_lines)
    print(msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
