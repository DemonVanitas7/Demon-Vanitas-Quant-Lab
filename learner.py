import json
import os
import pandas as pd


def build_learned_profiles(trades_csv: str, out_json: str) -> dict:
    """
    Analyzes accumulated backtest trades to learn per (symbol, strategy):
      - Best entry timing (E1_EARLY vs E2_CONFIRMED vs E3_RETEST)
      - Highest-expectancy pre-entry reaction tag
      - Best exit / trailing protocol (X1-X4) & median MFE RRR
    """
    if not os.path.exists(trades_csv):
        return {}

    df = pd.read_csv(trades_csv)
    if df.empty:
        return {}

    profiles = {}
    exit_cols = {
        "X1_FIXED_2.5R": "x1_fixed_r",
        "X2_PARTIAL_2R_TRAIL": "x2_partial_r",
        "X3_ALLIN_TRAIL": "x3_allin_r",
        "X4_ADAPTIVE_TRAIL": "x4_adaptive_r",
    }

    for (sym, strat), grp in df.groupby(["symbol", "strategy"]):
        best_combo = None
        for entry_type, e_grp in grp.groupby("entry_type"):
            if len(e_grp) < 3:
                continue
            for exit_name, col in exit_cols.items():
                exp_r = float(e_grp[col].mean())
                win_rate = float((e_grp[col] > 0).mean() * 100.0)
                total_r = float(e_grp[col].sum())
                cand = {
                    "best_entry": entry_type,
                    "best_exit": exit_name,
                    "expectancy_r": round(exp_r, 3),
                    "total_r": round(total_r, 2),
                    "win_rate_pct": round(win_rate, 1),
                    "sample_trades": int(len(e_grp)),
                    "median_mfe_r": round(float(e_grp["mfe_r"].median()), 2),
                    "median_mae_r": round(float(e_grp["mae_r"].median()), 2),
                    "fast_runner_rate_pct": round(float(e_grp["fast_runner"].mean() * 100.0), 1),
                }
                if best_combo is None or cand["expectancy_r"] > best_combo["expectancy_r"]:
                    best_combo = cand

        if best_combo is None:
            continue

        best_col = exit_cols[best_combo["best_exit"]]
        sub = grp[grp["entry_type"] == best_combo["best_entry"]]
        react_stats = (
            sub.groupby("reaction_tag")[best_col]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=False)
        )
        top_react = react_stats.index[0] if not react_stats.empty else "ANY"
        best_combo["best_reaction_tag"] = top_react
        best_combo["trail_confirm_sign"] = (
            "Reach +1.5R in <=5 1H bars -> All-In 13 EMA Trail"
            if best_combo["best_exit"] in ("X3_ALLIN_TRAIL", "X4_ADAPTIVE_TRAIL")
            else "Bank 50% at 1:2R + 13 EMA Trail after +1.5R"
        )

        profiles.setdefault(sym, {})[strat] = best_combo

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)
    return profiles