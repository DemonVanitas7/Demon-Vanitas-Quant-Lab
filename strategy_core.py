import math
import numpy as np
import pandas as pd

WATCHLIST = ["EUR/USD", "GBP/USD", "USD/JPY", "GBP/JPY", "XAU/USD", "ETH/USD"]

ASSET_PROFILES = {
    "EUR/USD": {"decimals": 5, "sl_atr_max": 2.8, "pullback_bars": 5, "sweep_bars": 6, "ema_tol_atr": 0.12, "spread_pts": 0.00012},
    "GBP/USD": {"decimals": 5, "sl_atr_max": 2.8, "pullback_bars": 5, "sweep_bars": 6, "ema_tol_atr": 0.12, "spread_pts": 0.00015},
    "USD/JPY": {"decimals": 3, "sl_atr_max": 3.0, "pullback_bars": 6, "sweep_bars": 7, "ema_tol_atr": 0.15, "spread_pts": 0.015},
    "GBP/JPY": {"decimals": 3, "sl_atr_max": 3.2, "pullback_bars": 6, "sweep_bars": 7, "ema_tol_atr": 0.15, "spread_pts": 0.025},
    "XAU/USD": {"decimals": 2, "sl_atr_max": 3.5, "pullback_bars": 6, "sweep_bars": 8, "ema_tol_atr": 0.18, "spread_pts": 0.35},
    "ETH/USD": {"decimals": 2, "sl_atr_max": 3.5, "pullback_bars": 6, "sweep_bars": 8, "ema_tol_atr": 0.18, "spread_pts": 1.20},
}


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_c = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_c).abs(),
        (df["low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def prepare_timeframes(df_1h: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df_1h.copy().sort_index()
    df["ema13"] = df["close"].ewm(span=13, adjust=False).mean()
    df["ema55"] = df["close"].ewm(span=55, adjust=False).mean()
    df["atr14"] = calc_atr(df, 14)
    df["rng"] = (df["high"] - df["low"]).clip(lower=1e-9)
    df["body"] = (df["close"] - df["open"]).abs()
    df["body_ma20"] = df["body"].rolling(20).mean()
    df["vol_ma20"] = df["volume"].rolling(20).mean()

    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    df_4h = df.resample("4h").agg(agg).dropna()
    df_4h["ema13"] = df_4h["close"].ewm(span=13, adjust=False).mean()
    df_4h["ema55"] = df_4h["close"].ewm(span=55, adjust=False).mean()

    df_d1 = df.resample("1D").agg(agg).dropna()
    return df, df_4h, df_d1


def tag_pre_entry_reaction(row: pd.Series, direction: str, has_vol: bool) -> str:
    rng = float(row["rng"])
    body = float(row["body"])
    body_ratio = body / rng
    close_pos = (float(row["close"]) - float(row["low"])) / rng if direction == "BUY" else (float(row["high"]) - float(row["close"])) / rng
    wick_ratio = (
        (min(float(row["open"]), float(row["close"])) - float(row["low"])) / rng
        if direction == "BUY"
        else (float(row["high"]) - max(float(row["open"]), float(row["close"]))) / rng
    )
    vol_strong = (float(row["volume"]) >= float(row["vol_ma20"])) if has_vol else (body >= float(row["body_ma20"]) * 1.15)

    tags = []
    if body_ratio >= 0.55 and close_pos >= 0.75:
        tags.append("STRONG_DISPLACEMENT")
    elif wick_ratio >= 0.40:
        tags.append("REJECTION_WICK")
    else:
        tags.append("MODERATE_CLOSE")

    tags.append("VOL_EXPANSION" if vol_strong else "QUIET_VOL")
    return "+".join(tags)


def detect_signals_at_bar(
    symbol: str,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_d1: pd.DataFrame,
    idx: int,
) -> list[dict]:
    """Detects Strategy 3 (13/55 EMA) and Strategy 1 (Core SMC) setups at closed bar `idx`."""
    if idx < 70:
        return []

    prof = ASSET_PROFILES[symbol]
    d = prof["decimals"]
    c1 = df_1h.iloc[idx]
    prev1 = df_1h.iloc[idx - 1]
    ts = df_1h.index[idx]
    atr = float(c1["atr14"])
    if np.isnan(atr) or atr <= 0:
        return []

    h4_past = df_4h[df_4h.index <= ts - pd.Timedelta(hours=4)]
    d1_past = df_d1[df_d1.index <= ts - pd.Timedelta(days=1)]
    if len(h4_past) < 25 or len(d1_past) < 2:
        return []

    has_vol = float(df_1h["volume"].iloc[idx - 20 : idx + 1].sum()) > 0
    signals = []

    # --- STRATEGY 3: 13/55 EMA Trend Pullback ---
    c4 = h4_past.iloc[-1]
    h4_dir = None
    if c4["ema13"] > c4["ema55"] and c4["ema55"] > h4_past["ema55"].iloc[-4]:
        h4_dir = "BUY"
    elif c4["ema13"] < c4["ema55"] and c4["ema55"] < h4_past["ema55"].iloc[-4]:
        h4_dir = "SELL"

    if h4_dir:
        slope = float(c1["ema55"] - df_1h["ema55"].iloc[idx - 6])
        sep = abs(float(c1["ema13"] - c1["ema55"]))
        trend_ok = (
            (h4_dir == "BUY" and c1["ema13"] > c1["ema55"] and slope > 0.12 * atr)
            or (h4_dir == "SELL" and c1["ema13"] < c1["ema55"] and slope < -0.12 * atr)
        ) and sep >= 0.30 * atr

        recent10 = df_1h.iloc[idx - 9 : idx + 1]
        flips = int((recent10["close"] > recent10["ema55"]).astype(int).diff().abs().sum())

        pb_slice = df_1h.iloc[idx - prof["pullback_bars"] : idx]
        tol = prof["ema_tol_atr"] * atr
        if h4_dir == "BUY":
            pb_ok = bool(((pb_slice["low"] <= pb_slice["ema13"] + tol) & (pb_slice["close"] >= pb_slice["ema55"])).any())
            lower_wick = min(float(c1["open"]), float(c1["close"])) - float(c1["low"])
            is_rej = (c1["close"] > c1["open"]) and (lower_wick >= 0.35 * c1["rng"]) and (c1["close"] > c1["ema13"])
            is_eng = (c1["close"] > c1["open"]) and (c1["close"] > prev1["high"]) and (c1["body"] >= 0.45 * c1["rng"])
            sl = min(float(df_1h["low"].iloc[idx - 4 : idx + 1].min()), float(c1["ema55"])) - 0.25 * atr
        else:
            pb_ok = bool(((pb_slice["high"] >= pb_slice["ema13"] - tol) & (pb_slice["close"] <= pb_slice["ema55"])).any())
            upper_wick = float(c1["high"]) - max(float(c1["open"]), float(c1["close"]))
            is_rej = (c1["close"] < c1["open"]) and (upper_wick >= 0.35 * c1["rng"]) and (c1["close"] < c1["ema13"])
            is_eng = (c1["close"] < c1["open"]) and (c1["close"] < prev1["low"]) and (c1["body"] >= 0.45 * c1["rng"])
            sl = max(float(df_1h["high"].iloc[idx - 4 : idx + 1].max()), float(c1["ema55"])) + 0.25 * atr

        entry_e2 = float(c1["close"])
        sl_atr = abs(entry_e2 - sl) / atr
        if trend_ok and pb_ok and flips <= 1 and (is_rej or is_eng) and (0.3 <= sl_atr <= prof["sl_atr_max"]):
            signals.append({
                "symbol": symbol,
                "strategy": "S3_EMA",
                "direction": h4_dir,
                "signal_ts": ts,
                "entry_e1": round(float(c1["ema13"]), d),
                "entry_e2": round(entry_e2, d),
                "entry_e3": round((float(c1["open"]) + float(c1["close"])) / 2.0, d),
                "sl": round(sl, d),
                "atr": round(atr, d),
                "reaction_tag": tag_pre_entry_reaction(c1, h4_dir, has_vol),
            })

    # --- STRATEGY 1: Core SMC Sweep + 1H CHoCH ---
    h4_bull = h4_past["high"].iloc[-10:].max() > h4_past["high"].iloc[-25:-10].max()
    h4_bear = h4_past["low"].iloc[-10:].min() < h4_past["low"].iloc[-25:-10].min()
    pdl = float(d1_past.iloc[-1]["low"])
    pdh = float(d1_past.iloc[-1]["high"])
    sw_slice = df_1h.iloc[idx - prof["sweep_bars"] : idx]

    s1_dir = None
    if h4_bull and ((sw_slice["low"].min() < pdl) or (c1["low"] < pdl)) and (c1["close"] > pdl) and (c1["close"] > sw_slice["high"].iloc[-3:].max()):
        s1_dir = "BUY"
        sweep_ext = min(float(sw_slice["low"].min()), float(c1["low"]))
        sl = sweep_ext - 0.20 * atr
    elif h4_bear and ((sw_slice["high"].max() > pdh) or (c1["high"] > pdh)) and (c1["close"] < pdh) and (c1["close"] < sw_slice["low"].iloc[-3:].min()):
        s1_dir = "SELL"
        sweep_ext = max(float(sw_slice["high"].max()), float(c1["high"]))
        sl = sweep_ext + 0.20 * atr

    if s1_dir:
        entry_e2 = float(c1["close"])
        sl_atr = abs(entry_e2 - sl) / atr
        if 0.3 <= sl_atr <= prof["sl_atr_max"]:
            signals.append({
                "symbol": symbol,
                "strategy": "S1_SMC",
                "direction": s1_dir,
                "signal_ts": ts,
                "entry_e1": round(pdl if s1_dir == "BUY" else pdh, d),
                "entry_e2": round(entry_e2, d),
                "entry_e3": round((float(c1["open"]) + float(c1["close"])) / 2.0, d),
                "sl": round(sl, d),
                "atr": round(atr, d),
                "reaction_tag": tag_pre_entry_reaction(c1, s1_dir, has_vol),
            })

    return signals


def simulate_trade_variants(sig: dict, df_1h: pd.DataFrame, start_idx: int, max_hold_bars: int = 168) -> list[dict]:
    """
    Simulates E1 (Early), E2 (Confirmed), E3 (Retest) entries across X1-X4 exit modes,
    recording MAE, MFE, bars_to_1_5R, and realized R after spread deduction.
    """
    prof = ASSET_PROFILES[sig["symbol"]]
    spread = prof["spread_pts"]
    direction = sig["direction"]
    sl = sig["sl"]
    future = df_1h.iloc[start_idx + 1 : start_idx + 1 + max_hold_bars]
    if future.empty:
        return []

    variants = [
        ("E1_EARLY", sig["entry_e1"], 2),
        ("E2_CONFIRMED", sig["entry_e2"], 0),
        ("E3_RETEST", sig["entry_e3"], 4),
    ]

    results = []
    for entry_type, raw_entry, fill_window in variants:
        if fill_window == 0:
            fill_pos = 0
            fill_price = raw_entry + spread if direction == "BUY" else raw_entry - spread
        else:
            fill_pos = None
            for k in range(min(fill_window, len(future))):
                bar = future.iloc[k]
                if bar["low"] <= raw_entry <= bar["high"]:
                    fill_pos = k
                    break
            if fill_pos is None:
                continue
            fill_price = raw_entry + spread if direction == "BUY" else raw_entry - spread

        risk = (fill_price - sl) if direction == "BUY" else (sl - fill_price)
        if risk <= 0:
            continue

        run_df = future.iloc[fill_pos:]
        mae_r, mfe_r = 0.0, 0.0
        bars_to_1_5r = None

        x1_r, x2_r, x3_r = None, None, None
        x2_partial_locked = False
        trail_active = False

        for step, (_, bar) in enumerate(run_df.iterrows(), start=1):
            hi, lo, cl, ema13 = float(bar["high"]), float(bar["low"]), float(bar["close"]), float(bar["ema13"])

            if direction == "BUY":
                bar_fav = (hi - fill_price) / risk
                bar_adv = (fill_price - lo) / risk
                hit_sl = lo <= sl
                hit_2r = hi >= fill_price + 2.0 * risk
                hit_2_5r = hi >= fill_price + 2.5 * risk
                trail_exit = trail_active and (cl < ema13)
                close_r = (cl - fill_price) / risk
            else:
                bar_fav = (fill_price - lo) / risk
                bar_adv = (hi - fill_price) / risk
                hit_sl = hi >= sl
                hit_2r = lo <= fill_price - 2.0 * risk
                hit_2_5r = lo <= fill_price - 2.5 * risk
                trail_exit = trail_active and (cl > ema13)
                close_r = (fill_price - cl) / risk

            mfe_r = max(mfe_r, bar_fav)
            mae_r = max(mae_r, bar_adv)
            if bars_to_1_5r is None and bar_fav >= 1.5:
                bars_to_1_5r = step
                trail_active = True

            if x1_r is None:
                if hit_sl:
                    x1_r = -1.0
                elif hit_2_5r:
                    x1_r = 2.5

            if x2_r is None:
                if hit_sl and not x2_partial_locked:
                    x2_r = -1.0
                else:
                    if hit_2r and not x2_partial_locked:
                        x2_partial_locked = True
                    if trail_exit:
                        rem_r = max(0.0, close_r) if x2_partial_locked else close_r
                        x2_r = (0.5 * 2.0 + 0.5 * rem_r) if x2_partial_locked else rem_r

            if x3_r is None:
                if hit_sl and not trail_active:
                    x3_r = -1.0
                elif trail_exit:
                    x3_r = close_r

            if x1_r is not None and x2_r is not None and x3_r is not None:
                break

        last_cl = float(run_df.iloc[-1]["close"])
        eod_r = ((last_cl - fill_price) / risk) if direction == "BUY" else ((fill_price - last_cl) / risk)
        x1_r = round(x1_r if x1_r is not None else eod_r, 2)
        x2_r = round(x2_r if x2_r is not None else ((0.5 * 2.0 + 0.5 * eod_r) if x2_partial_locked else eod_r), 2)
        x3_r = round(x3_r if x3_r is not None else eod_r, 2)

        fast_runner = (bars_to_1_5r is not None) and (bars_to_1_5r <= 5)
        x4_r = x3_r if fast_runner else x2_r

        results.append({
            "symbol": sig["symbol"],
            "strategy": sig["strategy"],
            "direction": direction,
            "signal_ts": str(sig["signal_ts"]),
            "entry_type": entry_type,
            "reaction_tag": sig["reaction_tag"],
            "entry_price": round(fill_price, prof["decimals"]),
            "sl": sl,
            "mae_r": round(mae_r, 2),
            "mfe_r": round(mfe_r, 2),
            "bars_to_1_5r": bars_to_1_5r if bars_to_1_5r is not None else -1,
            "fast_runner": int(fast_runner),
            "x1_fixed_r": x1_r,
            "x2_partial_r": x2_r,
            "x3_allin_r": x3_r,
            "x4_adaptive_r": x4_r,
        })

    return results