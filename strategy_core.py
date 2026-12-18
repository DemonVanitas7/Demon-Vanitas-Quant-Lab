#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Upgraded Full-Playbook Strategy Core (v2)
===================================================================
Implements the exact audited 3-Strategy Playbook rules (matching Repo 1):
  - Strategy 1 (SMC 4H->1H):
      * 4H Directional Bias (zero-lookahead completed 4H swings + EMA 55)
      * External-swing Premium/Discount + OTE Fib (61.8%-79%) confluence
      * Valid Order Block (OB) + Unfilled FVG (>= 80% unmitigated, >= 0.15*ATR)
      * Displacement >= 1.2*ATR, Fresh OB touch cap (max 2 touches)
      * Calibrated ATR tolerances: 0.15-0.25*ATR near-miss, 0.20*ATR wick-sweep
      * Opposing OB clearance check before 1:2R
  - Strategy 3 (Dual-Tier EMA 55/13):
      * Tier A: EMA 55 Retest (Booming Bulls primary — ignore 1st breakout,
        retest within 0.20-0.35*ATR, wick dip <= 0.25*ATR, solid body >= 40%,
        height >= 0.45*ATR)
      * Tier B: EMA 13 Pullback (only when EMA 13/55 fanned >= 0.35*ATR,
        retest within 0.15-0.25*ATR)
      * 4H EMA slope alignment + Chop-Killer reset (> 0.10*ATR flips across EMA 55)
      * Anti-Chase cap (<= 0.30R from ideal zone edge)
  - Guardrails:
      * Spread <= 12% of SL distance, NY Rollover blackout (21:00-23:00 UTC)
      * Volume >= 20 MA confirmation bonus (gracefully neutral if spot feed vol == 0)
      * Quantitative 0-100 Setup Scorecard
      * Exit simulations: X1 (Fixed 1:2R), X2 (Playbook Default 50% @ 2R + 13 EMA trail),
        X4 (Adaptive: +1.5R within 5H -> all-in 13 EMA trail, else X2)
"""

import numpy as np
import pandas as pd

MAX_SPREAD_SL_RATIO = 0.12

ASSET_SPECS = {
    "EUR/USD": {"spread_pts": 0.00012, "sl_min_atr": 0.50, "sl_max_atr": 2.80, "ema55_tol": 0.28, "ema13_tol": 0.20, "ob_tol": 0.20, "pip_size": 0.0001, "pip_val_lot": 10.0},
    "GBP/USD": {"spread_pts": 0.00015, "sl_min_atr": 0.50, "sl_max_atr": 2.80, "ema55_tol": 0.28, "ema13_tol": 0.20, "ob_tol": 0.20, "pip_size": 0.0001, "pip_val_lot": 10.0},
    "USD/JPY": {"spread_pts": 0.015,   "sl_min_atr": 0.50, "sl_max_atr": 2.80, "ema55_tol": 0.28, "ema13_tol": 0.20, "ob_tol": 0.20, "pip_size": 0.01,   "pip_val_lot": 6.6},
    "GBP/JPY": {"spread_pts": 0.025,   "sl_min_atr": 0.50, "sl_max_atr": 3.00, "ema55_tol": 0.30, "ema13_tol": 0.22, "ob_tol": 0.22, "pip_size": 0.01,   "pip_val_lot": 6.6},
    "XAU/USD": {"spread_pts": 0.35,    "sl_min_atr": 0.60, "sl_max_atr": 3.20, "ema55_tol": 0.32, "ema13_tol": 0.22, "ob_tol": 0.22, "pip_size": 0.10,   "pip_val_lot": 10.0},
    "ETH/USD": {"spread_pts": 1.20,    "sl_min_atr": 0.60, "sl_max_atr": 3.50, "ema55_tol": 0.35, "ema13_tol": 0.25, "ob_tol": 0.25, "pip_size": 1.00,   "pip_val_lot": 1.0},
}


def add_indicators(df):
    df = df.copy()
    prev_c = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_c).abs(),
            (df["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    df["vol_ma20"] = df["volume"].rolling(20, min_periods=5).mean()
    return df


def build_4h_context(df_1h):
    """
    Zero-lookahead 4H structure + EMA context resampled from 1H bars.
    Every 4H row is shifted by 1 so bar i on 1H ONLY reads the last CLOSED 4H bar.
    """
    tmp = df_1h.set_index("datetime")
    df_4h = (
        tmp.resample("4h", label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
    )
    if len(df_4h) < 35:
        return pd.DataFrame()

    df_4h = add_indicators(df_4h)
    df_4h["ema13_slope"] = df_4h["ema13"] - df_4h["ema13"].shift(2)
    df_4h["ema55_slope"] = df_4h["ema55"] - df_4h["ema55"].shift(3)

    # External 30-bar (5-day) 4H swing high/low for Premium/Discount + OTE Fib
    df_4h["ext_hi"] = df_4h["high"].rolling(30, min_periods=15).max()
    df_4h["ext_lo"] = df_4h["low"].rolling(30, min_periods=15).min()

    # Recent BOS/CHoCH directional bias on 4H
    prev_10_hi = df_4h["high"].rolling(10, min_periods=5).max().shift(1)
    prev_10_lo = df_4h["low"].rolling(10, min_periods=5).min().shift(1)
    bos_up = df_4h["close"] > prev_10_hi
    bos_dn = df_4h["close"] < prev_10_lo
    struct_dir = pd.Series(0, index=df_4h.index, dtype=int)
    cur = 0
    for idx in range(len(df_4h)):
        if bool(bos_up.iloc[idx]):
            cur = 1
        elif bool(bos_dn.iloc[idx]):
            cur = -1
        struct_dir.iloc[idx] = cur
    df_4h["struct_dir"] = struct_dir

    cols = ["close", "ema13", "ema55", "atr", "ema13_slope", "ema55_slope", "ext_hi", "ext_lo", "struct_dir"]
    return df_4h[cols].shift(1)


def get_4h_row(htf_4h, dt):
    if htf_4h.empty:
        return None
    bucket = dt.floor("4h")
    if bucket in htf_4h.index:
        row = htf_4h.loc[bucket]
        if np.isfinite(row["ema55"]) and np.isfinite(row["atr"]) and row["atr"] > 0:
            return row
    # Fallback to last available completed 4H bar <= bucket
    prior = htf_4h.loc[:bucket]
    if prior.empty:
        return None
    row = prior.iloc[-1]
    if np.isfinite(row["ema55"]) and np.isfinite(row["atr"]) and row["atr"] > 0:
        return row
    return None


def find_fresh_smc_zones(df, i, direction, lookback=60):
    """
    Finds valid Order Blocks + Unfilled FVGs strictly before bar i:
      - Impulse displacement candle >= 1.2 * ATR
      - FVG gap height >= 0.15 * ATR
      - FVG < 80% mitigated prior to bar i
      - OB touch count <= 2 (fresh 1st/2nd touch cap)
    Returns list of dicts (most recent first).
    """
    start_k = max(2, i - lookback)
    zones = []
    highs = df["high"].values
    lows = df["low"].values
    opens = df["open"].values
    closes = df["close"].values
    atrs = df["atr"].values

    for k in range(i - 2, start_k, -1):
        atr_k = float(atrs[k])
        if not np.isfinite(atr_k) or atr_k <= 0:
            continue

        disp_body = abs(closes[k] - opens[k])
        if disp_body < 1.2 * atr_k:
            continue

        if direction == "BUY":
            if closes[k] <= opens[k]:
                continue
            # Bullish FVG between candle k-1 high and candle k+1 low
            fvg_lo = float(highs[k - 1])
            fvg_hi = float(lows[k + 1])
            fvg_h = fvg_hi - fvg_lo
            if fvg_h < 0.15 * atr_k:
                continue
            ob_lo = float(lows[k - 1])
            ob_hi = float(highs[k - 1])

            # Check mitigation & touch count from k+2 up to i-1
            if k + 2 < i:
                min_after = float(np.min(lows[k + 2 : i]))
                filled_pct = max(0.0, (fvg_hi - min_after) / fvg_h)
                if filled_pct >= 0.80:
                    continue
                # Hard invalidation if body closed below OB low
                if float(np.min(closes[k + 2 : i])) < ob_lo - 0.10 * atr_k:
                    continue
                touches = int(np.sum(lows[k + 2 : i] <= ob_hi + 0.15 * atr_k))
                if touches > 2:
                    continue
            else:
                touches = 0

            zones.append({
                "ob_lo": ob_lo,
                "ob_hi": ob_hi,
                "fvg_lo": fvg_lo,
                "fvg_hi": fvg_hi,
                "zone_edge": max(ob_hi, fvg_hi),
                "touches": touches,
                "age": i - k,
            })
        else:
            if closes[k] >= opens[k]:
                continue
            # Bearish FVG between candle k+1 high and candle k-1 low
            fvg_hi = float(lows[k - 1])
            fvg_lo = float(highs[k + 1])
            fvg_h = fvg_hi - fvg_lo
            if fvg_h < 0.15 * atr_k:
                continue
            ob_lo = float(lows[k - 1])
            ob_hi = float(highs[k - 1])

            if k + 2 < i:
                max_after = float(np.max(highs[k + 2 : i]))
                filled_pct = max(0.0, (max_after - fvg_lo) / fvg_h)
                if filled_pct >= 0.80:
                    continue
                if float(np.max(closes[k + 2 : i])) > ob_hi + 0.10 * atr_k:
                    continue
                touches = int(np.sum(highs[k + 2 : i] >= ob_lo - 0.15 * atr_k))
                if touches > 2:
                    continue
            else:
                touches = 0

            zones.append({
                "ob_lo": ob_lo,
                "ob_hi": ob_hi,
                "fvg_lo": fvg_lo,
                "fvg_hi": fvg_hi,
                "zone_edge": min(ob_lo, fvg_lo),
                "touches": touches,
                "age": i - k,
            })

        if len(zones) >= 3:
            break

    return zones


def evaluate_bar_setup(symbol, df, htf_4h, i, spec=None):
    """
    Evaluates bar i on 1H for ALL audited setups (Strategy 1 SMC + Strategy 3 Dual-Tier EMA).
    Returns: (best_setup_dict or None, skip_reason_str)
    """
    if spec is None:
        spec = ASSET_SPECS.get(symbol, ASSET_SPECS["EUR/USD"])

    if i < 75 or i >= len(df):
        return None, "warmup"

    row = df.iloc[i]
    dt = row["datetime"]
    if dt.hour in (21, 22):
        return None, "ny_rollover_blackout"

    atr = float(row["atr"])
    if not np.isfinite(atr) or atr <= 0:
        return None, "invalid_atr"

    hrow = get_4h_row(htf_4h, dt)
    if hrow is None:
        return None, "no_4h_context"

    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
    e13, e55 = float(row["ema13"]), float(row["ema55"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    body_ratio = body / rng
    upper_wick = (h - max(o, c)) / rng
    lower_wick = (min(o, c) - l) / rng

    vol = float(row["volume"])
    vol_ma = float(row["vol_ma20"]) if np.isfinite(row["vol_ma20"]) else 0.0
    has_vol = vol > 0.0 and vol_ma > 0.0
    vol_ok = (not has_vol) or (vol >= 0.95 * vol_ma)
    vol_strong = has_vol and (vol >= 1.20 * vol_ma)

    # 4H Bias & External Swing Premium/Discount + OTE Fib
    h_close = float(hrow["close"])
    h_e13 = float(hrow["ema13"])
    h_e55 = float(hrow["ema55"])
    h_atr = float(hrow["atr"])
    h_slope = float(hrow["ema13_slope"]) if np.isfinite(hrow["ema13_slope"]) else 0.0
    h_struct = int(hrow["struct_dir"])
    ext_hi = float(hrow["ext_hi"]) if np.isfinite(hrow["ext_hi"]) else h
    ext_lo = float(hrow["ext_lo"]) if np.isfinite(hrow["ext_lo"]) else l
    ext_rng = max(ext_hi - ext_lo, 1e-9)

    htf_bull = (h_close > h_e55 and h_e13 >= h_e55) or (h_struct == 1 and h_slope > 0)
    htf_bear = (h_close < h_e55 and h_e13 <= h_e55) or (h_struct == -1 and h_slope < 0)

    # External-swing retracement position
    # For BUY: 0.0 = ext_hi, 1.0 = ext_lo -> Discount > 0.50, OTE in [0.618, 0.79]
    buy_retrace = (ext_hi - c) / ext_rng
    # For SELL: 0.0 = ext_lo, 1.0 = ext_hi -> Premium > 0.50, OTE in [0.618, 0.79]
    sell_retrace = (c - ext_lo) / ext_rng

    # Chop-Killer on 1H EMA 55 (count decisive closes > 0.10*ATR across EMA 55 in last 10 bars)
    win_c = df["close"].iloc[i - 10 : i].values
    win_e = df["ema55"].iloc[i - 10 : i].values
    sides = []
    for wc, we in zip(win_c, win_e):
        if wc > we + 0.10 * atr:
            sides.append(1)
        elif wc < we - 0.10 * atr:
            sides.append(-1)
    ema55_flips = sum(1 for a, b in zip(sides, sides[1:]) if a != b)

    candidates = []

    # ==========================================================================
    # STRATEGY 1: SMC (4H Bias + Fresh OB/FVG + Premium/Discount + OTE + Sweep)
    # ==========================================================================
    ob_tol = float(spec["ob_tol"]) * atr
    recent_hi20 = float(df["high"].iloc[i - 20 : i].max())
    recent_lo20 = float(df["low"].iloc[i - 20 : i].min())

    # --- SMC BUY ---
    if htf_bull and buy_retrace >= 0.45:
        in_ote = 0.60 <= buy_retrace <= 0.82
        zones = find_fresh_smc_zones(df, i, "BUY", lookback=60)
        swept_liq = l < recent_lo20 - 0.10 * atr and c > recent_lo20
        bull_trig = (c > o and body_ratio >= 0.40) or (c >= o and lower_wick >= 0.35)

        if zones and bull_trig:
            z = zones[0]
            tapped_zone = (l <= z["zone_edge"] + ob_tol) and (l >= z["ob_lo"] - 0.20 * atr) and (c > z["ob_lo"])
            if tapped_zone:
                sl = min(l, z["ob_lo"]) - 0.20 * atr
                risk = abs(c - sl)
                chase_r = max(0.0, (c - z["zone_edge"]) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    # Check opposing bearish OB clearance before 1:2R
                    opp_zones = find_fresh_smc_zones(df, i, "SELL", lookback=50)
                    tp2 = c + 2.0 * risk
                    blocked = any(c < oz["ob_lo"] < tp2 for oz in opp_zones)
                    if not blocked:
                        score = 62
                        score += 10 if buy_retrace >= 0.50 else 4
                        score += 8 if in_ote else 0
                        score += 7 if swept_liq else 0
                        score += 6 if z["touches"] == 0 else 2
                        score += 5 if vol_strong else (3 if vol_ok else -4)
                        tag = "SMC_OTE_SWEEP" if (in_ote and swept_liq) else ("SMC_OTE_OB" if in_ote else "SMC_OB_FVG")
                        candidates.append({
                            "strategy": "SMC_OB_FVG",
                            "direction": "BUY",
                            "entry": c,
                            "sl": sl,
                            "score": score,
                            "reaction_tag": tag,
                            "exit_pref": "X2_DEFAULT",
                            "note": f"4H Bull OB+FVG ({'OTE ' if in_ote else ''}Disc {buy_retrace*100:.0f}%, touch #{z['touches']+1})",
                        })

    # --- SMC SELL ---
    if htf_bear and sell_retrace >= 0.45:
        in_ote = 0.60 <= sell_retrace <= 0.82
        zones = find_fresh_smc_zones(df, i, "SELL", lookback=60)
        swept_liq = h > recent_hi20 + 0.10 * atr and c < recent_hi20
        bear_trig = (c < o and body_ratio >= 0.40) or (c <= o and upper_wick >= 0.35)

        if zones and bear_trig:
            z = zones[0]
            tapped_zone = (h >= z["zone_edge"] - ob_tol) and (h <= z["ob_hi"] + 0.20 * atr) and (c < z["ob_hi"])
            if tapped_zone:
                sl = max(h, z["ob_hi"]) + 0.20 * atr
                risk = abs(sl - c)
                chase_r = max(0.0, (z["zone_edge"] - c) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    opp_zones = find_fresh_smc_zones(df, i, "BUY", lookback=50)
                    tp2 = c - 2.0 * risk
                    blocked = any(tp2 < oz["ob_hi"] < c for oz in opp_zones)
                    if not blocked:
                        score = 62
                        score += 10 if sell_retrace >= 0.50 else 4
                        score += 8 if in_ote else 0
                        score += 7 if swept_liq else 0
                        score += 6 if z["touches"] == 0 else 2
                        score += 5 if vol_strong else (3 if vol_ok else -4)
                        tag = "SMC_OTE_SWEEP" if (in_ote and swept_liq) else ("SMC_OTE_OB" if in_ote else "SMC_OB_FVG")
                        candidates.append({
                            "strategy": "SMC_OB_FVG",
                            "direction": "SELL",
                            "entry": c,
                            "sl": sl,
                            "score": score,
                            "reaction_tag": tag,
                            "exit_pref": "X2_DEFAULT",
                            "note": f"4H Bear OB+FVG ({'OTE ' if in_ote else ''}Prem {sell_retrace*100:.0f}%, touch #{z['touches']+1})",
                        })

    # ==========================================================================
    # STRATEGY 3: DUAL-TIER EMA (Tier A: EMA 55 Retest | Tier B: EMA 13 Pullback)
    # ==========================================================================
    anti_doji = (body_ratio >= 0.40) and (rng >= 0.45 * atr)
    if ema55_flips <= 1 and anti_doji:
        ema55_tol = float(spec["ema55_tol"]) * atr
        ema13_tol = float(spec["ema13_tol"]) * atr
        above_cnt = sum(1 for s in sides if s == 1)
        below_cnt = sum(1 for s in sides if s == -1)
        sep_atr = abs(e13 - e55) / atr

        # --- Tier A: EMA 55 Retest (Booming Bulls Primary New-Swing Entry) ---
        if htf_bull and h_slope > 0 and above_cnt >= 3:
            if (l <= e55 + ema55_tol) and (l >= e55 - 0.25 * atr) and (c > e55) and (c > o):
                sl = min(l, float(df["low"].iloc[i - 3 : i + 1].min())) - 0.20 * atr
                risk = abs(c - sl)
                chase_r = max(0.0, (c - (e55 + ema55_tol)) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    score = 68 + (6 if ema55_flips == 0 else 0) + (6 if lower_wick >= 0.25 else 2) + (6 if vol_strong else (3 if vol_ok else -3)) + (4 if e13 > e55 else 0)
                    candidates.append({
                        "strategy": "EMA55_RETEST",
                        "direction": "BUY",
                        "entry": c,
                        "sl": sl,
                        "score": score,
                        "reaction_tag": "EMA55_CLEAN_RETEST" if ema55_flips == 0 else "EMA55_RETEST",
                        "exit_pref": "X4_OPEN_SKY" if (ema55_flips == 0 and h_slope > 0) else "X2_DEFAULT",
                        "note": f"4H Bull + EMA55 retest ({above_cnt} bars above, {ema55_flips} flips)",
                    })

        if htf_bear and h_slope < 0 and below_cnt >= 3:
            if (h >= e55 - ema55_tol) and (h <= e55 + 0.25 * atr) and (c < e55) and (c < o):
                sl = max(h, float(df["high"].iloc[i - 3 : i + 1].max())) + 0.20 * atr
                risk = abs(sl - c)
                chase_r = max(0.0, ((e55 - ema55_tol) - c) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    score = 68 + (6 if ema55_flips == 0 else 0) + (6 if upper_wick >= 0.25 else 2) + (6 if vol_strong else (3 if vol_ok else -3)) + (4 if e13 < e55 else 0)
                    candidates.append({
                        "strategy": "EMA55_RETEST",
                        "direction": "SELL",
                        "entry": c,
                        "sl": sl,
                        "score": score,
                        "reaction_tag": "EMA55_CLEAN_RETEST" if ema55_flips == 0 else "EMA55_RETEST",
                        "exit_pref": "X4_OPEN_SKY" if (ema55_flips == 0 and h_slope < 0) else "X2_DEFAULT",
                        "note": f"4H Bear + EMA55 retest ({below_cnt} bars below, {ema55_flips} flips)",
                    })

        # --- Tier B: EMA 13 Pullback (Runaway Trend Continuation) ---
        if sep_atr >= 0.35:
            if htf_bull and h_slope > 0 and e13 > e55 and (l <= e13 + ema13_tol) and (c > e13) and (c > o):
                sl = min(l, float(df["low"].iloc[i - 2 : i + 1].min())) - 0.20 * atr
                risk = abs(c - sl)
                chase_r = max(0.0, (c - (e13 + ema13_tol)) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    score = 65 + (6 if sep_atr >= 0.70 else 2) + (5 if lower_wick >= 0.25 else 2) + (6 if vol_strong else (3 if vol_ok else -3)) + (4 if ema55_flips == 0 else 0)
                    candidates.append({
                        "strategy": "EMA13_PULLBACK",
                        "direction": "BUY",
                        "entry": c,
                        "sl": sl,
                        "score": score,
                        "reaction_tag": "EMA13_STRONG_TREND" if sep_atr >= 0.70 else "EMA13_PULLBACK",
                        "exit_pref": "X4_OPEN_SKY" if sep_atr >= 0.70 else "X2_DEFAULT",
                        "note": f"4H Bull + EMA13 pullback (fan {sep_atr:.2f} ATR)",
                    })

            if htf_bear and h_slope < 0 and e13 < e55 and (h >= e13 - ema13_tol) and (c < e13) and (c < o):
                sl = max(h, float(df["high"].iloc[i - 2 : i + 1].max())) + 0.20 * atr
                risk = abs(sl - c)
                chase_r = max(0.0, ((e13 - ema13_tol) - c) / max(risk, 1e-9))
                if chase_r <= 0.30:
                    score = 65 + (6 if sep_atr >= 0.70 else 2) + (5 if upper_wick >= 0.25 else 2) + (6 if vol_strong else (3 if vol_ok else -3)) + (4 if ema55_flips == 0 else 0)
                    candidates.append({
                        "strategy": "EMA13_PULLBACK",
                        "direction": "SELL",
                        "entry": c,
                        "sl": sl,
                        "score": score,
                        "reaction_tag": "EMA13_STRONG_TREND" if sep_atr >= 0.70 else "EMA13_PULLBACK",
                        "exit_pref": "X4_OPEN_SKY" if sep_atr >= 0.70 else "X2_DEFAULT",
                        "note": f"4H Bear + EMA13 pullback (fan {sep_atr:.2f} ATR)",
                    })

    if not candidates:
        return None, "no_setup"

    spread = float(spec["spread_pts"])
    candidates.sort(key=lambda x: x["score"], reverse=True)

    for cand in candidates:
        sl_dist = abs(cand["entry"] - cand["sl"])
        if sl_dist < spec["sl_min_atr"] * atr or sl_dist > spec["sl_max_atr"] * atr:
            continue
        spread_ratio = spread / sl_dist
        if spread_ratio > MAX_SPREAD_SL_RATIO:
            continue

        tp2 = cand["entry"] + 2.0 * sl_dist if cand["direction"] == "BUY" else cand["entry"] - 2.0 * sl_dist
        tp3 = cand["entry"] + 3.0 * sl_dist if cand["direction"] == "BUY" else cand["entry"] - 3.0 * sl_dist
        cand["score"] = int(min(98, max(50, cand["score"])))
        cand["risk_pts"] = round(sl_dist, 5)
        cand["spread_sl_pct"] = round(spread_ratio * 100.0, 1)
        cand["tp2"] = round(tp2, 5)
        cand["tp3"] = round(tp3, 5)
        cand["entry"] = round(cand["entry"], 5)
        cand["sl"] = round(cand["sl"], 5)
        cand["atr"] = round(atr, 5)
        return cand, "ok"

    return None, "filtered_sl_or_spread"


def simulate_swing_exits(df, entry_idx, direction, raw_entry, sl, spread_pts, max_bars=240):
    """
    Conservative 1H exit simulator (max hold 240H = ~2 weeks, worst-case SL-first):
      - r_x1: Fixed 1:2.0R
      - r_x2: Playbook Default (50% banked at 1:2R + SL to BE + 13 EMA trail on runner)
      - r_x4: Adaptive Open-Sky (if +1.5R hit within 5H -> all-in 13 EMA trail; else X2)
    """
    entry = raw_entry + spread_pts if direction == "BUY" else raw_entry - spread_pts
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
                if lo <= sl:
                    r_x1 = -1.0
                elif hi >= tp20:
                    r_x1 = 2.0

            if r_x2 is None:
                if not x2_banked:
                    if lo <= x2_sl:
                        r_x2, exit_x2 = -1.0, j
                    elif hi >= tp20:
                        x2_banked, x2_sl = True, entry
                else:
                    if lo <= x2_sl:
                        r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((x2_sl - entry) / risk), j
                    elif cl < e13 and cl > entry:
                        r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk), j

            if r_x4 is None:
                if not x4_fast and not x4_banked:
                    if lo <= x4_sl:
                        r_x4, exit_x4 = -1.0, j
                    elif held <= 5 and hi >= tp15:
                        x4_fast, x4_sl = True, entry
                    elif hi >= tp20:
                        x4_banked, x4_sl = True, entry
                elif x4_fast:
                    if lo <= x4_sl:
                        r_x4, exit_x4 = (x4_sl - entry) / risk, j
                    elif cl < e13 and cl > entry + 0.5 * risk:
                        r_x4, exit_x4 = (cl - entry) / risk, j
                else:
                    if lo <= x4_sl:
                        r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((x4_sl - entry) / risk), j
                    elif cl < e13 and cl > entry:
                        r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk), j
        else:
            if r_x1 is None:
                if hi >= sl:
                    r_x1 = -1.0
                elif lo <= tp20:
                    r_x1 = 2.0

            if r_x2 is None:
                if not x2_banked:
                    if hi >= x2_sl:
                        r_x2, exit_x2 = -1.0, j
                    elif lo <= tp20:
                        x2_banked, x2_sl = True, entry
                else:
                    if hi >= x2_sl:
                        r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((entry - x2_sl) / risk), j
                    elif cl > e13 and cl < entry:
                        r_x2, exit_x2 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk), j

            if r_x4 is None:
                if not x4_fast and not x4_banked:
                    if hi >= x4_sl:
                        r_x4, exit_x4 = -1.0, j
                    elif held <= 5 and lo <= tp15:
                        x4_fast, x4_sl = True, entry
                    elif lo <= tp20:
                        x4_banked, x4_sl = True, entry
                elif x4_fast:
                    if hi >= x4_sl:
                        r_x4, exit_x4 = (entry - x4_sl) / risk, j
                    elif cl > e13 and cl < entry - 0.5 * risk:
                        r_x4, exit_x4 = (entry - cl) / risk, j
                else:
                    if hi >= x4_sl:
                        r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((entry - x4_sl) / risk), j
                    elif cl > e13 and cl < entry:
                        r_x4, exit_x4 = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk), j

        if r_x1 is not None and r_x2 is not None and r_x4 is not None:
            break

    last_cl = float(df.iloc[end_i]["close"])
    mtm = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    if r_x1 is None:
        r_x1 = mtm
    if r_x2 is None:
        r_x2, exit_x2 = (0.5 * 2.0 + 0.5 * mtm) if x2_banked else mtm, end_i
    if r_x4 is None:
        r_x4, exit_x4 = (0.5 * 2.0 + 0.5 * mtm) if x4_banked else mtm, end_i

    return {
        "r_x1": round(float(r_x1), 3),
        "r_x2": round(float(r_x2), 3),
        "r_x4": round(float(r_x4), 3),
        "exit_idx": int(exit_x2 if exit_x2 is not None else end_i),
        "hold_hrs": round(float((exit_x2 if exit_x2 is not None else end_i) - entry_idx), 1),
    }


def backtest_month_symbol(symbol, df_1h, month_str, m_start, m_end):
    """Runs full Playbook v2 backtest on 1 symbol for 1 month (1 active trade at a time)."""
    if df_1h.empty or len(df_1h) < 120:
        return []
    spec = ASSET_SPECS[symbol]
    df = add_indicators(df_1h)
    htf_4h = build_4h_context(df)
    trades = []
    busy_until = -1

    for i in range(75, len(df) - 2):
        if i <= busy_until:
            continue
        dt = df.iloc[i]["datetime"]
        if not (m_start <= dt <= m_end):
            continue

        setup, _ = evaluate_bar_setup(symbol, df, htf_4h, i, spec)
        if not setup or setup["score"] < 65:
            continue

        sim = simulate_swing_exits(df, i, setup["direction"], setup["entry"], setup["sl"], spec["spread_pts"])
        if sim is None:
            continue

        busy_until = sim["exit_idx"]
        trades.append({
            "month": month_str,
            "symbol": symbol,
            "datetime_utc": dt.strftime("%Y-%m-%d %H:%M"),
            "strategy": setup["strategy"],
            "reaction_tag": setup["reaction_tag"],
            "direction": setup["direction"],
            "score": setup["score"],
            "entry": setup["entry"],
            "sl": setup["sl"],
            "risk_pts": setup["risk_pts"],
            "spread_sl_pct": setup["spread_sl_pct"],
            "r_x1": sim["r_x1"],
            "r_x2": sim["r_x2"],
            "r_x4": sim["r_x4"],
            "hold_hrs": sim["hold_hrs"],
        })
    return trades
