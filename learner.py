#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Behavioral Profile Learner (v2)
=========================================================
Aggregates results/backtest_trades.csv across all completed months and learns
pair-specific edge profiles saved to results/learned_profiles.json:
  - Best exit mode per pair (X2_DEFAULT vs X4_ADAPTIVE vs X1_FIXED_2R)
  - Best & worst strategies/reaction tags per pair
  - Score modifier (+/- points) for Repo 1 live scanner
  - Expectancy Gate status (COLLECTING / PASS / BORDERLINE / FAIL)
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
PROFILES_JSON = RESULTS_DIR / "learned_profiles.json"


def _stats(series):
    arr = pd.to_numeric(series, errors="coerce").dropna().values
    n = len(arr)
    if n == 0:
        return {"trades": 0, "wr_pct": 0.0, "exp_r": 0.0, "net_r": 0.0, "pf": 0.0, "max_dd_r": 0.0}
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    gw = float(np.sum(wins))
    gl = abs(float(np.sum(losses)))
    pf = round(gw / gl, 2) if gl > 0 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = round(float(np.max(peak - eq)) if len(eq) else 0.0, 2)
    return {
        "trades": int(n),
        "wr_pct": round((len(wins) / n) * 100.0, 1),
        "exp_r": round(float(np.mean(arr)), 3),
        "net_r": round(float(np.sum(arr)), 2),
        "pf": pf,
        "max_dd_r": max_dd,
    }


def learn_profiles(df_trades, months_done=1):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    profiles = {
        "engine_version": "v2_full_playbook",
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "months_completed": int(months_done),
        "overall": {},
        "pairs": {},
    }

    if df_trades is None or df_trades.empty:
        with open(PROFILES_JSON, "w", encoding="utf-8") as f:
            json.dump(profiles, f, indent=2)
        return profiles

    profiles["overall"] = {
        "X1_FIXED_2R": _stats(df_trades["r_x1"]),
        "X2_DEFAULT": _stats(df_trades["r_x2"]),
        "X4_ADAPTIVE": _stats(df_trades["r_x4"]),
    }

    for sym, grp in df_trades.groupby("symbol"):
        s_x1 = _stats(grp["r_x1"])
        s_x2 = _stats(grp["r_x2"])
        s_x4 = _stats(grp["r_x4"])

        best_exit, best_s = max(
            [("X2_DEFAULT", s_x2), ("X4_ADAPTIVE", s_x4), ("X1_FIXED_2R", s_x1)],
            key=lambda x: (x[1]["exp_r"], x[1]["net_r"]),
        )
        r_col = {"X1_FIXED_2R": "r_x1", "X2_DEFAULT": "r_x2", "X4_ADAPTIVE": "r_x4"}[best_exit]

        # Strategy breakdown
        strat_map = {}
        good_tags, weak_tags = [], []
        for st_name, sgrp in grp.groupby("strategy"):
            strat_map[st_name] = _stats(sgrp[r_col])

        for tag_name, tgrp in grp.groupby("reaction_tag"):
            ts = _stats(tgrp[r_col])
            if ts["trades"] >= 4:
                if ts["exp_r"] >= 0.15:
                    good_tags.append(tag_name)
                elif ts["exp_r"] <= -0.10:
                    weak_tags.append(tag_name)

        n = best_s["trades"]
        if n < 20:
            gate = "COLLECTING"
            score_mod = 0
        elif best_s["exp_r"] >= 0.15 and best_s["pf"] >= 1.35:
            gate = "PASS"
            score_mod = 5
        elif best_s["exp_r"] >= 0.05:
            gate = "BORDERLINE"
            score_mod = 0
        else:
            gate = "FAIL"
            score_mod = -8

        profiles["pairs"][sym] = {
            "best_exit": best_exit,
            "metrics": best_s,
            "gate_status": gate,
            "score_modifier": score_mod,
            "strategies": strat_map,
            "boost_tags": good_tags,
            "avoid_tags": weak_tags,
        }

    with open(PROFILES_JSON, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)

    return profiles
