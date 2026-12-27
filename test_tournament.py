#!/usr/bin/env python3
"""
Automated Verification Suite for the 2-Box ICT Tournament Engine.
Runs fast, offline, and deterministically on synthetic OHLCV fixtures before
any Twelve Data API credits are spent.
"""

import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from tournament_core import (
    BOX_LIST,
    TOURNAMENT_PAIRS,
    add_indicators,
    build_4h_context,
    check_inducement_sweep,
    compute_ftmo_sizing_and_commission,
    is_in_killzone,
    run_all_boxes_on_dataframe,
    simulate_method_a_exit,
)


def make_synthetic_1h(n_bars=400, start_price=1.2800, trend=0.00012, seed=42):
    rng = np.random.default_rng(seed)
    dts = pd.date_range("2026-06-01 00:00:00", periods=n_bars, freq="1h", tz="UTC")
    opens, highs, lows, closes, vols = [], [], [], [], []
    p = start_price
    for i in range(n_bars):
        drift = trend + np.sin(i / 14.0) * 0.0006
        shock = rng.normal(0.0, 0.0007)
        o = p
        c = o + drift + shock
        hi = max(o, c) + abs(rng.normal(0.0004, 0.0002))
        lo = min(o, c) - abs(rng.normal(0.0004, 0.0002))
        opens.append(o)
        highs.append(hi)
        lows.append(lo)
        closes.append(c)
        vols.append(float(rng.integers(500, 2000)))
        p = c
    return pd.DataFrame(
        {"datetime": dts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}
    )


class TestICTTournament(unittest.TestCase):
    def test_killzone_ist_utc_mapping(self):
        # London KZ: 12:30-14:30 IST == 07:00-09:00 UTC (1H opens 07, 08)
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 6, 0, tzinfo=timezone.utc)), (False, "OUTSIDE_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 7, 0, tzinfo=timezone.utc)), (True, "LONDON_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 8, 0, tzinfo=timezone.utc)), (True, "LONDON_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)), (False, "OUTSIDE_KZ"))

        # NY AM KZ: 18:30-20:30 IST == 13:00-15:00 UTC (1H opens 13, 14)
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)), (False, "OUTSIDE_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 13, 0, tzinfo=timezone.utc)), (True, "NY_AM_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 14, 0, tzinfo=timezone.utc)), (True, "NY_AM_KZ"))
        self.assertEqual(is_in_killzone(datetime(2026, 6, 1, 15, 0, tzinfo=timezone.utc)), (False, "OUTSIDE_KZ"))

    def test_4h_zero_lookahead_shift(self):
        df = make_synthetic_1h(300)
        htf = build_4h_context(df)
        self.assertFalse(htf.empty)
        # First shifted 4H row must be NaN (cannot peek at unclosed first 4H bar)
        self.assertTrue(pd.isna(htf.iloc[0]["close"]))

    def test_inducement_skips_first_pullback_and_passes_after_sweep(self):
        # Construct deterministic price sequence after impulse at k=10 (BUY zone_edge=1.2000)
        n = 25
        dts = pd.date_range("2026-06-01 00:00:00", periods=n, freq="1h", tz="UTC")
        lows = np.full(n, 1.2050)
        highs = np.full(n, 1.2080)
        opens = np.full(n, 1.2060)
        closes = np.full(n, 1.2065)

        # Case 1: Immediate pullback to zone at bar 14 with NO prior pivot low above zone -> MUST FAIL
        df_no_idm = pd.DataFrame(
            {"datetime": dts, "open": opens, "high": highs, "low": lows, "close": closes, "volume": 1000.0}
        )
        zone = {"impulse_idx": 10, "zone_edge": 1.2000}
        ok1, _, reason1 = check_inducement_sweep(df_no_idm, i=14, direction="BUY", zone=zone, atr=0.0010)
        self.assertFalse(ok1)
        self.assertEqual(reason1, "skip_first_pullback_no_idm")

        # Case 2: Internal pivot low forms at bar 14 (low=1.2030 > 1.2000 + 0.05*ATR),
        #         bounces at bar 15 (1.2060), then sweeps below 1.2030 down to 1.2001 on bar 17 -> MUST PASS
        lows2 = lows.copy()
        lows2[13] = 1.2055
        lows2[14] = 1.2030   # Confirmed internal pivot low (IDM)
        lows2[15] = 1.2055
        lows2[16] = 1.2040
        lows2[17] = 1.2001   # Sweeps IDM (1.2030) into OB/FVG!
        df_idm = pd.DataFrame(
            {"datetime": dts, "open": opens, "high": highs, "low": lows2, "close": closes, "volume": 1000.0}
        )
        ok2, idm_lvl, reason2 = check_inducement_sweep(df_idm, i=17, direction="BUY", zone=zone, atr=0.0010)
        self.assertTrue(ok2)
        self.assertAlmostEqual(idm_lvl, 1.2030, places=4)
        self.assertEqual(reason2, "idm_swept_ok")

    def test_ftmo_commission_and_method_a_exit(self):
        # 20-pip SL on GBP/USD with $50 risk (0.50% of $10k) -> 0.25 lots -> $1.25 commission (0.025R)
        lots, risk_usd, comm_usd, comm_r = compute_ftmo_sizing_and_commission("GBP/USD", 1.28000, 1.27800)
        self.assertAlmostEqual(risk_usd, 50.0, places=2)
        self.assertAlmostEqual(lots, 0.25, places=2)
        self.assertAlmostEqual(comm_usd, 1.25, places=2)
        self.assertAlmostEqual(comm_r, 0.025, places=4)

        # Build synthetic 1H path where BUY hits +2.0R (50% banked), forms higher swing low at +1.0R, then tags trail
        dts = pd.date_range("2026-06-01 00:00:00", periods=30, freq="1h", tz="UTC")
        rows = []
        # Entry at idx 5: raw_entry=1.28000, spread=0.00015 -> eff_entry=1.28015, sl=1.27815 (risk=0.00200)
        # tp2 = 1.28415
        path = [
            (1.2795, 1.2802, 1.2790, 1.2800),  # 0..5 warmup
        ] * 6 + [
            (1.2801, 1.2820, 1.2795, 1.2818),  # 6: rises
            (1.2818, 1.2845, 1.2815, 1.2842),  # 7: hits TP2 (1.28415) -> 50% banked, SL->BE
            (1.2842, 1.2855, 1.2830, 1.2850),  # 8
            (1.2850, 1.2852, 1.2825, 1.2835),  # 9: pivot low candidate at 1.2825
            (1.2835, 1.2860, 1.2832, 1.2858),  # 10: confirms pivot low at idx 9 -> trail SL moves near 1.2825
            (1.2858, 1.2860, 1.2820, 1.2822),  # 11: tags structural trail above BE!
        ]
        while len(path) < 30:
            path.append((1.2822, 1.2825, 1.2818, 1.2820))
        df = pd.DataFrame(
            {
                "datetime": dts,
                "open": [x[0] for x in path],
                "high": [x[1] for x in path],
                "low": [x[2] for x in path],
                "close": [x[3] for x in path],
                "volume": [1000.0] * 30,
            }
        )
        df = add_indicators(df)
        sim = simulate_method_a_exit(df, entry_idx=5, direction="BUY", raw_entry=1.28000, sl=1.27815, symbol="GBP/USD")
        self.assertIsNotNone(sim)
        self.assertEqual(sim["exit_reason"], "STRUCT_TRAIL")
        # Must bank 50% at 2R (+1.0R) plus positive runner above BE, minus commission
        self.assertGreater(sim["r_method_a_gross"], 1.40)
        self.assertLess(sim["r_method_a_net"], sim["r_method_a_gross"])

    def test_end_to_end_smoke_all_boxes(self):
        df = make_synthetic_1h(420)
        m_start = df["datetime"].iloc[100]
        m_end = df["datetime"].iloc[360]
        rows = run_all_boxes_on_dataframe("GBP/USD", df, "2026-06", m_start, m_end)
        self.assertIsInstance(rows, list)
        self.assertEqual(len(BOX_LIST), 3)
        self.assertEqual(len(TOURNAMENT_PAIRS), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
