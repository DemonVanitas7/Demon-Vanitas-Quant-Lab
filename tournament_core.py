#!/usr/bin/env python3
"""
Demon Vanitas Quant Lab — Lightweight 2-Box ICT Tournament Core (v1)
====================================================================
Isolated research module for Repo 2 Quant Lab. Does NOT touch Repo 3 (live
scanner) or Repo 4 (Trade CEO).

Compares 3 competing SMC engines on identical 1H/4H data, exits, and costs:
  - BOX0_BASE_SMC   : Control — exact Repo 2 Strategy 1 SMC baseline
  - BOX1_KILLZONE   : Control + ICT Killzone time gate only
                      * London KZ : 12:30-14:30 IST (07:00-09:00 UTC -> 1H opens 07, 08)
                      * NY AM KZ  : 18:30-20:30 IST (13:00-15:00 UTC -> 1H opens 13, 14)
  - BOX2_INDUCEMENT : Control + Inducement (IDM) liquidity sweep gate only
                      * Identifies the first internal pullback swing formed after
                        the displacement leg (retail bait / IDM).
                      * Skips premature taps; triggers ONLY after price sweeps
                        beyond that IDM level into the fresh OB+FVG and rejects.

Uniform Execution, Exit & Cost Rules (All 3 Boxes):
  - 5 Core Pairs : GBP/USD, EUR/USD, USD/JPY, GBP/JPY, XAU/USD
  - Timeframes   : 1H execution + zero-lookahead completed 4H structure/bias
  - Risk Sizing  : 0.50% uniform risk per trade ($50.00 on $10,000 ref balance)
  - Costs        : Live FTMO spread + $5.00 per standard lot round-turn commission
  - Exit Engine  : Method A (Playbook Default)
                   * SL untouched until 1:2.0R (strict anti-choke)
                   * At 1:2.0R: bank 50% partial (+1.00R gross), move SL to BE
                   * Remaining 50% runner: structural 1H swing trail (3-bar pivot
                     HL/LH above/below BE), worst-case SL-first intrabar check,
                     max hold 240H (~2 weeks).
"""

import numpy as np
import pandas as pd

MAX_SPREAD_SL_RATIO = 0.12
RISK_PCT_PER_TRADE = 0.005          # 0.50% uniform risk
REF_ACCOUNT_USD = 10000.0           # $10,000 FTMO swing reference equity
FTMO_COMMISSION_PER_LOT = 5.0       # $5.00 round-turn commission per 1.00 lot

# Core 5 pairs for the 2-Box ICT Tournament (excludes ETH/USD)
TOURNAMENT_PAIRS = [
    "GBP/USD",
    "EUR/USD",
    "USD/JPY",
    "GBP/JPY",
    "XAU/USD",
]

# Exact Repo 2 ASSET_SPECS (live FTMO spreads & pip values per 1.00 lot)
ASSET_SPECS = {
    "EUR/USD": {
        "spread_pts": 0.00012,
        "sl_min_atr": 0.50,
        "sl_max_atr": 2.80,
        "ob_tol": 0.20,
        "pip_size": 0.0001,
        "pip_val_lot": 10.0,
    },
    "GBP/USD": {
        "spread_pts": 0.00015,
        "sl_min_atr": 0.50,
        "sl_max_atr": 2.80,
        "ob_tol": 0.20,
        "pip_size": 0.0001,
        "pip_val_lot": 10.0,
    },
    "USD/JPY": {
        "spread_pts": 0.015,
        "sl_min_atr": 0.50,
        "sl_max_atr": 2.80,
        "ob_tol": 0.20,
        "pip_size": 0.01,
        "pip_val_lot": 6.6,
    },
    "GBP/JPY": {
        "spread_pts": 0.025,
        "sl_min_atr": 0.50,
        "sl_max_atr": 3.00,
        "ob_tol": 0.22,
        "pip_size": 0.01,
        "pip_val_lot": 6.6,
    },
    "XAU/USD": {
        "spread_pts": 0.35,
        "sl_min_atr": 0.60,
        "sl_max_atr": 3.20,
        "ob_tol": 0.22,
        "pip_size": 0.10,
        "pip_val_lot": 10.0,
    },
}

# ICT Killzone UTC entry hours (1H candle open timestamps in UTC):
#   London KZ : 12:30-14:30 IST == 07:00-09:00 UTC -> 1H bars opening 07:00, 08:00
#   NY AM KZ  : 18:30-20:30 IST == 13:00-15:00 UTC -> 1H bars opening 13:00, 14:00
KILLZONE_LONDON_UTC_HOURS = (7, 8)
KILLZONE_NY_AM_UTC_HOURS = (13, 14)
ALL_KILLZONE_UTC_HOURS = KILLZONE_LONDON_UTC_HOURS + KILLZONE_NY_AM_UTC_HOURS

BOX_LIST = [
    "BOX0_BASE_SMC",
    "BOX1_KILLZONE",
    "BOX2_INDUCEMENT",
]


def is_in_killzone(dt_utc):
    """
    Returns (bool, session_label) for London (12:30-14:30 IST / 07:00-09:00 UTC)
    and NY AM (18:30-20:30 IST / 13:00-15:00 UTC) 1H bars.
    """
    hr = int(dt_utc.hour)
    if hr in KILLZONE_LONDON_UTC_HOURS:
        return True, "LONDON_KZ"
    if hr in KILLZONE_NY_AM_UTC_HOURS:
        return True, "NY_AM_KZ"
    return False, "OUTSIDE_KZ"


def add_indicators(df):
    """Adds ATR(14), EMA(13), EMA(55), and 20-bar Volume MA (matching Repo 2)."""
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
    Shifted by 1 bar so 1H bar i ONLY sees the last CLOSED 4H candle.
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
    df_4h["ext_hi"] = df_4h["high"].rolling(30, min_periods=15).max()
    df_4h["ext_lo"] = df_4h["low"].rolling(30, min_periods=15).min()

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

    cols = [
        "close",
        "ema13",
        "ema55",
        "atr",
        "ema13_slope",
        "ema55_slope",
        "ext_hi",
        "ext_lo",
        "struct_dir",
    ]
    return df_4h[cols].shift(1)


def get_4h_row(htf_4h, dt):
    """Fetches last completed 4H bar <= dt."""
    if htf_4h.empty:
        return None
    bucket = dt.floor("4h")
    if bucket in htf_4h.index:
        row = htf_4h.loc[bucket]
        if np.isfinite(row["ema55"]) and np.isfinite(row["atr"]) and row["atr"] > 0:
            return row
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
      - Impulse displacement body >= 1.2 * ATR
      - FVG gap height >= 0.15 * ATR
      - FVG < 80% mitigated prior to bar i
      - OB not invalidated by body close beyond OB edge (0.10 * ATR tolerance)
      - OB touch count <= 2 (fresh 1st/2nd touch cap)
    Stores `impulse_idx` (k) so Box 2 can locate post-impulse inducement cleanly.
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
            fvg_lo = float(highs[k - 1])
            fvg_hi = float(lows[k + 1])
            fvg_h = fvg_hi - fvg_lo
            if fvg_h < 0.15 * atr_k:
                continue
            ob_lo = float(lows[k - 1])
            ob_hi = float(highs[k - 1])

            if k + 2 < i:
                min_after = float(np.min(lows[k + 2 : i]))
                filled_pct = max(0.0, (fvg_hi - min_after) / fvg_h)
                if filled_pct >= 0.80:
                    continue
                if float(np.min(closes[k + 2 : i])) < ob_lo - 0.10 * atr_k:
                    continue
                touches = int(np.sum(lows[k + 2 : i] <= ob_hi + 0.15 * atr_k))
                if touches > 2:
                    continue
            else:
                touches = 0

            zones.append(
                {
                    "impulse_idx": int(k),
                    "ob_lo": ob_lo,
                    "ob_hi": ob_hi,
                    "fvg_lo": fvg_lo,
                    "fvg_hi": fvg_hi,
                    "zone_edge": max(ob_hi, fvg_hi),
                    "touches": touches,
                    "age": int(i - k),
                }
            )
        else:
            if closes[k] >= opens[k]:
                continue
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

            zones.append(
                {
                    "impulse_idx": int(k),
                    "ob_lo": ob_lo,
                    "ob_hi": ob_hi,
                    "fvg_lo": fvg_lo,
                    "fvg_hi": fvg_hi,
                    "zone_edge": min(ob_lo, fvg_lo),
                    "touches": touches,
                    "age": int(i - k),
                }
            )

        if len(zones) >= 3:
            break

    return zones


def check_inducement_sweep(df, i, direction, zone, atr):
    """
    Box 2 ICT Inducement (IDM) Rule:
      1. After the impulse leg (k = zone['impulse_idx']), look strictly between
         k+2 and i-1 for the FIRST internal pullback swing sitting in front of
         the OB/FVG (this is retail bait / inducement):
         - For BUY : a confirmed 3-bar pivot low (low[m] < low[m-1] and
                     low[m] <= low[m+1]) strictly above the zone edge
                     (low[m] > zone['zone_edge'] + 0.05 * atr).
         - For SELL: a confirmed 3-bar pivot high (high[m] > high[m-1] and
                     high[m] >= high[m+1]) strictly below the zone edge
                     (high[m] < zone['zone_edge'] - 0.05 * atr).
      2. If NO such internal pullback bait formed before bar i, the current tap
         is the FIRST pullback -> skip it as bait (returns False).
      3. Once an IDM level exists at bar m, confirm liquidity was swept beyond
         that IDM level on or before bar i (between m+1 and i inclusive):
         - BUY : min(low[m+1 : i+1]) < idm_level - 0.02 * atr
         - SELL: max(high[m+1 : i+1]) > idm_level + 0.02 * atr
    Returns: (passed_bool, idm_level_or_None, reason_str)
    """
    k = int(zone["impulse_idx"])
    # Need at least k+2 .. i-2 to confirm a 3-bar pivot strictly before bar i
    if i - k < 4:
        return False, None, "no_idm_yet_too_early"

    highs = df["high"].values
    lows = df["low"].values
    zone_edge = float(zone["zone_edge"])

    idm_idx = None
    idm_level = None

    if direction == "BUY":
        # Scan forward from impulse completion to find the FIRST internal pivot low above zone
        for m in range(k + 2, i - 1):
            if lows[m] < lows[m - 1] and lows[m] <= lows[m + 1]:
                if lows[m] > zone_edge + 0.05 * atr:
                    idm_idx = m
                    idm_level = float(lows[m])
                    break
        if idm_idx is None:
            return False, None, "skip_first_pullback_no_idm"

        swept = float(np.min(lows[idm_idx + 1 : i + 1])) < (idm_level - 0.02 * atr)
        if not swept:
            return False, idm_level, "idm_not_swept"
        return True, round(idm_level, 5), "idm_swept_ok"
    else:
        # Scan forward from impulse completion to find the FIRST internal pivot high below zone
        for m in range(k + 2, i - 1):
            if highs[m] > highs[m - 1] and highs[m] >= highs[m + 1]:
                if highs[m] < zone_edge - 0.05 * atr:
                    idm_idx = m
                    idm_level = float(highs[m])
                    break
        if idm_idx is None:
            return False, None, "skip_first_pullback_no_idm"

        swept = float(np.max(highs[idm_idx + 1 : i + 1])) > (idm_level + 0.02 * atr)
        if not swept:
            return False, idm_level, "idm_not_swept"
        return True, round(idm_level, 5), "idm_swept_ok"


def evaluate_smc_box_bar(symbol, df, htf_4h, i, box_name, spec=None):
    """
    Evaluates bar i strictly for Strategy 1 SMC under the specified tournament box:
      - BOX0_BASE_SMC   : Base SMC control
      - BOX1_KILLZONE   : Base SMC + Killzone time gate (London & NY AM IST)
      - BOX2_INDUCEMENT : Base SMC + Inducement liquidity sweep gate
    Returns: (setup_dict or None, reason_str)
    """
    if box_name not in BOX_LIST:
        raise ValueError(f"Unknown box_name: {box_name}")

    if spec is None:
        spec = ASSET_SPECS.get(symbol, ASSET_SPECS["EUR/USD"])

    if i < 75 or i >= len(df):
        return None, "warmup"

    row = df.iloc[i]
    dt = row["datetime"]

    # Standard Repo 2 NY Rollover Blackout (21:00-23:00 UTC)
    if dt.hour in (21, 22):
        return None, "ny_rollover_blackout"

    # Box 1 isolated gate: ICT Killzone hours
    in_kz, kz_session = is_in_killzone(dt)
    if box_name == "BOX1_KILLZONE" and not in_kz:
        return None, "outside_killzone"

    atr = float(row["atr"])
    if not np.isfinite(atr) or atr <= 0:
        return None, "invalid_atr"

    hrow = get_4h_row(htf_4h, dt)
    if hrow is None:
        return None, "no_4h_context"

    o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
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
    h_slope = float(hrow["ema13_slope"]) if np.isfinite(hrow["ema13_slope"]) else 0.0
    h_struct = int(hrow["struct_dir"])
    ext_hi = float(hrow["ext_hi"]) if np.isfinite(hrow["ext_hi"]) else h
    ext_lo = float(hrow["ext_lo"]) if np.isfinite(hrow["ext_lo"]) else l
    ext_rng = max(ext_hi - ext_lo, 1e-9)

    htf_bull = (h_close > h_e55 and h_e13 >= h_e55) or (h_struct == 1 and h_slope > 0)
    htf_bear = (h_close < h_e55 and h_e13 <= h_e55) or (h_struct == -1 and h_slope < 0)

    buy_retrace = (ext_hi - c) / ext_rng
    sell_retrace = (c - ext_lo) / ext_rng

    ob_tol = float(spec["ob_tol"]) * atr
    recent_hi20 = float(df["high"].iloc[i - 20 : i].max())
    recent_lo20 = float(df["low"].iloc[i - 20 : i].min())

    candidates = []
    idm_skip_seen = False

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
                idm_ok, idm_lvl, idm_reason = (True, None, "not_required")
                if box_name == "BOX2_INDUCEMENT":
                    idm_ok, idm_lvl, idm_reason = check_inducement_sweep(df, i, "BUY", z, atr)
                    if not idm_ok:
                        idm_skip_seen = True

                if idm_ok:
                    sl = min(l, z["ob_lo"]) - 0.20 * atr
                    risk = abs(c - sl)
                    chase_r = max(0.0, (c - z["zone_edge"]) / max(risk, 1e-9))
                    if chase_r <= 0.30:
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
                            tag = (
                                "SMC_OTE_SWEEP"
                                if (in_ote and swept_liq)
                                else ("SMC_OTE_OB" if in_ote else "SMC_OB_FVG")
                            )
                            candidates.append(
                                {
                                    "box": box_name,
                                    "strategy": "SMC_OB_FVG",
                                    "direction": "BUY",
                                    "entry": c,
                                    "sl": sl,
                                    "score": score,
                                    "reaction_tag": tag,
                                    "kz_session": kz_session,
                                    "idm_level": idm_lvl,
                                    "idm_status": idm_reason,
                                    "note": f"4H Bull OB+FVG ({'OTE ' if in_ote else ''}Disc {buy_retrace*100:.0f}%, touch #{z['touches']+1})",
                                }
                            )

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
                idm_ok, idm_lvl, idm_reason = (True, None, "not_required")
                if box_name == "BOX2_INDUCEMENT":
                    idm_ok, idm_lvl, idm_reason = check_inducement_sweep(df, i, "SELL", z, atr)
                    if not idm_ok:
                        idm_skip_seen = True

                if idm_ok:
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
                            tag = (
                                "SMC_OTE_SWEEP"
                                if (in_ote and swept_liq)
                                else ("SMC_OTE_OB" if in_ote else "SMC_OB_FVG")
                            )
                            candidates.append(
                                {
                                    "box": box_name,
                                    "strategy": "SMC_OB_FVG",
                                    "direction": "SELL",
                                    "entry": c,
                                    "sl": sl,
                                    "score": score,
                                    "reaction_tag": tag,
                                    "kz_session": kz_session,
                                    "idm_level": idm_lvl,
                                    "idm_status": idm_reason,
                                    "note": f"4H Bear OB+FVG ({'OTE ' if in_ote else ''}Prem {sell_retrace*100:.0f}%, touch #{z['touches']+1})",
                                }
                            )

    if not candidates:
        return None, ("filtered_no_idm_sweep" if idm_skip_seen else "no_smc_setup")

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
        cand["score"] = int(min(98, max(50, cand["score"])))
        cand["risk_pts"] = round(sl_dist, 5)
        cand["spread_sl_pct"] = round(spread_ratio * 100.0, 1)
        cand["tp2"] = round(tp2, 5)
        cand["entry"] = round(cand["entry"], 5)
        cand["sl"] = round(cand["sl"], 5)
        cand["atr"] = round(atr, 5)
        return cand, "ok"

    return None, "filtered_sl_or_spread"


def compute_ftmo_sizing_and_commission(symbol, entry_after_spread, sl, account_usd=REF_ACCOUNT_USD, risk_pct=RISK_PCT_PER_TRADE):
    """
    Computes exact 0.50% risk lot size and FTMO $5/lot round-turn commission
    in both USD and R-multiples so tighter SLs realistically pay higher R friction.
    """
    spec = ASSET_SPECS[symbol]
    risk_usd = account_usd * risk_pct
    risk_pts = abs(entry_after_spread - sl)
    if risk_pts <= 0:
        return 0.0, risk_usd, 0.0, 0.0

    sl_pips = risk_pts / spec["pip_size"]
    raw_lots = risk_usd / max(sl_pips * spec["pip_val_lot"], 1e-9)
    lots = max(0.01, round(raw_lots, 2))
    comm_usd = round(lots * FTMO_COMMISSION_PER_LOT, 2)
    comm_r = round(comm_usd / max(risk_usd, 1e-9), 4)
    return lots, round(risk_usd, 2), comm_usd, comm_r


def simulate_method_a_exit(
    df,
    entry_idx,
    direction,
    raw_entry,
    sl,
    symbol,
    account_usd=REF_ACCOUNT_USD,
    risk_pct=RISK_PCT_PER_TRADE,
    max_bars=240,
):
    """
    Uniform Method A Exit Simulator (Playbook Default) with live FTMO spread + $5/lot commission:
      1. Entry shifted by live FTMO spread (BUY: +spread, SELL: -spread).
      2. SL stays strictly untouched until 1:2.0R (worst-case SL-first intrabar).
      3. Once 1:2.0R hits:
         - Bank 50% partial at +2.0R (+1.00R locked).
         - Move stop on remaining 50% runner to Breakeven (`entry`).
      4. Structural Trail on the 50% runner:
         - After each confirmed 3-bar 1H swing pivot (bar j-1 confirmed once bar j closes):
           * BUY : if pivot low > current trail SL -> raise SL to pivot low - 0.05*ATR
           * SELL: if pivot high < current trail SL -> lower SL to pivot high + 0.05*ATR
         - Also computes Repo 2's X2 (13 EMA runner trail) side-by-side for parity verification.
      5. Deducts exact FTMO $5.00/lot round-turn commission in R and USD.
    """
    spec = ASSET_SPECS[symbol]
    spread_pts = float(spec["spread_pts"])
    entry = raw_entry + spread_pts if direction == "BUY" else raw_entry - spread_pts
    risk = abs(entry - sl)
    if risk <= 0:
        return None

    lots, risk_usd, comm_usd, comm_r = compute_ftmo_sizing_and_commission(
        symbol, entry, sl, account_usd=account_usd, risk_pct=risk_pct
    )

    tp20 = entry + 2.0 * risk if direction == "BUY" else entry - 2.0 * risk
    end_i = min(len(df) - 1, entry_idx + max_bars)

    # Method A (50% @ 2R + Structural Swing Trail)
    ma_banked = False
    ma_sl = sl
    r_ma_gross = None
    exit_ma = None
    exit_reason = "TIME_EXIT"

    # Parity check: Repo 2 X2 (50% @ 2R + 13 EMA Trail)
    x2_banked = False
    x2_sl = sl
    r_x2_gross = None

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    ema13s = df["ema13"].values
    atrs = df["atr"].values

    for j in range(entry_idx + 1, end_i + 1):
        hi = float(highs[j])
        lo = float(lows[j])
        cl = float(closes[j])
        e13 = float(ema13s[j])
        atr_j = float(atrs[j]) if np.isfinite(atrs[j]) else 0.0

        if direction == "BUY":
            # --- Method A ---
            if r_ma_gross is None:
                if not ma_banked:
                    if lo <= ma_sl:
                        r_ma_gross, exit_ma, exit_reason = -1.0, j, "SL_HIT"
                    elif hi >= tp20:
                        ma_banked = True
                        ma_sl = entry
                else:
                    if lo <= ma_sl:
                        runner_r = (ma_sl - entry) / risk
                        r_ma_gross = 0.5 * 2.0 + 0.5 * runner_r
                        exit_ma = j
                        exit_reason = "STRUCT_TRAIL" if runner_r > 0.01 else "BE_RUNNER"
                    elif j >= entry_idx + 3:
                        # Bar j-1 is a confirmed 3-bar pivot low (zero-lookahead at close of bar j)
                        p_idx = j - 1
                        if lows[p_idx] < lows[p_idx - 1] and lows[p_idx] <= lows[j]:
                            cand_sl = float(lows[p_idx]) - 0.05 * atr_j
                            if cand_sl > ma_sl and cand_sl < cl:
                                ma_sl = cand_sl

            # --- Repo 2 X2 parity ---
            if r_x2_gross is None:
                if not x2_banked:
                    if lo <= x2_sl:
                        r_x2_gross = -1.0
                    elif hi >= tp20:
                        x2_banked, x2_sl = True, entry
                else:
                    if lo <= x2_sl:
                        r_x2_gross = 0.5 * 2.0 + 0.5 * ((x2_sl - entry) / risk)
                    elif cl < e13 and cl > entry:
                        r_x2_gross = 0.5 * 2.0 + 0.5 * ((cl - entry) / risk)
        else:
            # --- Method A ---
            if r_ma_gross is None:
                if not ma_banked:
                    if hi >= ma_sl:
                        r_ma_gross, exit_ma, exit_reason = -1.0, j, "SL_HIT"
                    elif lo <= tp20:
                        ma_banked = True
                        ma_sl = entry
                else:
                    if hi >= ma_sl:
                        runner_r = (entry - ma_sl) / risk
                        r_ma_gross = 0.5 * 2.0 + 0.5 * runner_r
                        exit_ma = j
                        exit_reason = "STRUCT_TRAIL" if runner_r > 0.01 else "BE_RUNNER"
                    elif j >= entry_idx + 3:
                        p_idx = j - 1
                        if highs[p_idx] > highs[p_idx - 1] and highs[p_idx] >= highs[j]:
                            cand_sl = float(highs[p_idx]) + 0.05 * atr_j
                            if cand_sl < ma_sl and cand_sl > cl:
                                ma_sl = cand_sl

            # --- Repo 2 X2 parity ---
            if r_x2_gross is None:
                if not x2_banked:
                    if hi >= x2_sl:
                        r_x2_gross = -1.0
                    elif lo <= tp20:
                        x2_banked, x2_sl = True, entry
                else:
                    if hi >= x2_sl:
                        r_x2_gross = 0.5 * 2.0 + 0.5 * ((entry - x2_sl) / risk)
                    elif cl > e13 and cl < entry:
                        r_x2_gross = 0.5 * 2.0 + 0.5 * ((entry - cl) / risk)

        if r_ma_gross is not None and r_x2_gross is not None:
            break

    last_cl = float(closes[end_i])
    mtm = (last_cl - entry) / risk if direction == "BUY" else (entry - last_cl) / risk
    if r_ma_gross is None:
        r_ma_gross = (0.5 * 2.0 + 0.5 * mtm) if ma_banked else mtm
        exit_ma = end_i
    if r_x2_gross is None:
        r_x2_gross = (0.5 * 2.0 + 0.5 * mtm) if x2_banked else mtm

    # Apply FTMO $5/lot round-turn commission
    r_ma_net = r_ma_gross - comm_r
    r_x2_net = r_x2_gross - comm_r
    net_usd = r_ma_net * risk_usd

    return {
        "lots": lots,
        "risk_usd": risk_usd,
        "comm_usd": comm_usd,
        "comm_r": round(comm_r, 4),
        "r_method_a_gross": round(float(r_ma_gross), 3),
        "r_method_a_net": round(float(r_ma_net), 3),
        "r_x2_net": round(float(r_x2_net), 3),
        "net_usd": round(float(net_usd), 2),
        "exit_reason": exit_reason,
        "exit_idx": int(exit_ma if exit_ma is not None else end_i),
        "hold_hrs": round(float((exit_ma if exit_ma is not None else end_i) - entry_idx), 1),
    }


def backtest_box_month_symbol(symbol, df_1h, month_str, m_start, m_end, box_name, min_score=65):
    """
    Runs a single tournament box (BOX0 / BOX1 / BOX2) on 1 symbol for 1 month
    (strictly 1 open trade at a time per box/symbol).
    """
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

        setup, _ = evaluate_smc_box_bar(symbol, df, htf_4h, i, box_name=box_name, spec=spec)
        if not setup or setup["score"] < min_score:
            continue

        sim = simulate_method_a_exit(
            df=df,
            entry_idx=i,
            direction=setup["direction"],
            raw_entry=setup["entry"],
            sl=setup["sl"],
            symbol=symbol,
        )
        if sim is None:
            continue

        busy_until = sim["exit_idx"]
        trades.append(
            {
                "box": box_name,
                "month": month_str,
                "symbol": symbol,
                "datetime_utc": dt.strftime("%Y-%m-%d %H:%M"),
                "kz_session": setup["kz_session"],
                "strategy": setup["strategy"],
                "reaction_tag": setup["reaction_tag"],
                "direction": setup["direction"],
                "score": setup["score"],
                "entry": setup["entry"],
                "sl": setup["sl"],
                "risk_pts": setup["risk_pts"],
                "spread_sl_pct": setup["spread_sl_pct"],
                "idm_level": setup["idm_level"],
                "lots": sim["lots"],
                "comm_usd": sim["comm_usd"],
                "comm_r": sim["comm_r"],
                "r_method_a_gross": sim["r_method_a_gross"],
                "r_method_a_net": sim["r_method_a_net"],
                "r_x2_net": sim["r_x2_net"],
                "net_usd": sim["net_usd"],
                "exit_reason": sim["exit_reason"],
                "hold_hrs": sim["hold_hrs"],
            }
        )
    return trades


def run_all_boxes_on_dataframe(symbol, df_1h, month_str, m_start, m_end, min_score=65):
    """
    Evaluates ALL 3 tournament boxes on the EXACT SAME pre-fetched 1H dataframe
    so zero extra API calls are spent and comparisons are 100% apples-to-apples.
    """
    all_rows = []
    for box_name in BOX_LIST:
        rows = backtest_box_month_symbol(
            symbol=symbol,
            df_1h=df_1h,
            month_str=month_str,
            m_start=m_start,
            m_end=m_end,
            box_name=box_name,
            min_score=min_score,
        )
        all_rows.extend(rows)
    return all_rows
