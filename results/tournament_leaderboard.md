# Demon Vanitas Quant Lab — 2-Box ICT Tournament Leaderboard
- **Updated:** 2026-12-28 04:34 IST | **Progress:** `23/23` months | **Exit:** Method A (50% @ 2R + Structural Trail) | **Costs:** Live FTMO Spread + `$5/lot`

## Overall Box Comparison
| Box | Trades | /Mo | Win Rate | Net Exp (R) | Net R | Net USD ($10k) | Comm ($) | PF | Max DD | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BOX0_BASE_SMC** | 90 | 3.91 | 35.6% | +0.059R | +5.31R | $+265.41 | $55.45 | 1.09 | 13.99R (7.00%) | `CONTROL_BASELINE` |
| **BOX1_KILLZONE** | 24 | 1.04 | 33.3% | -0.003R | -0.06R | $-3.07 | $16.15 | 1.00 | 8.12R (4.06%) | `REJECT_KEEP_BASE` |
| **BOX2_INDUCEMENT** | 37 | 1.61 | 43.2% | +0.258R | +9.56R | $+477.98 | $23.65 | 1.45 | 4.42R (2.21%) | `CANDIDATE_WINNER_POST_20` |

## Pair-by-Pair Net R Breakdown
| Pair | BOX0 Base SMC | BOX1 Killzone | BOX2 Inducement |
|---|---|---|---|
| **GBP/USD** | +13.22R (15t, WR 53%) | +2.00R (2t, WR 50%) | +4.62R (6t, WR 50%) |
| **EUR/USD** | +0.97R (20t, WR 40%) | +0.36R (5t, WR 40%) | +8.71R (10t, WR 70%) |
| **USD/JPY** | +3.72R (11t, WR 46%) | -2.48R (5t, WR 20%) | -3.49R (6t, WR 17%) |
| **GBP/JPY** | -5.18R (17t, WR 24%) | -0.75R (4t, WR 25%) | +5.60R (6t, WR 67%) |
| **XAU/USD** | -7.41R (27t, WR 26%) | +0.82R (8t, WR 38%) | -5.88R (9t, WR 11%) |

## Promotion Gate Notes
- **BOX0_BASE_SMC** (`CONTROL_BASELINE`): Active Repo 2 SMC reference benchmark.
- **BOX1_KILLZONE** (`REJECT_KEEP_BASE`): Failed gate: low sample (24 < 30); exp -0.003R <= base +0.059R; PF 1.00 < gate 1.35
- **BOX2_INDUCEMENT** (`CANDIDATE_WINNER_POST_20`): Beat Box 0 on net expectancy, PF & DD! Park until 20/20 live lock finishes before promoting.
