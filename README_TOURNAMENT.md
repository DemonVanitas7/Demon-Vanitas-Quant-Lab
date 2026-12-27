# Demon Vanitas Quant Lab — 2-Box ICT Tournament (Repo 2)

A lightweight, isolated backtesting tournament built for **Repo 2 Quant Lab** to test whether adding isolated **ICT Killzone** or **ICT Inducement (IDM)** rules improves your base **Strategy 1 SMC** playbook—without touching **Repo 3 (Live Scanner)** or **Repo 4 (Trade CEO)** during your 20-trade live lock.

## Competing Boxes (Apples-to-Apples)

| Box | Engine Name | What Changes |
|---|---|---|
| **Box 0 (Control)** | `BOX0_BASE_SMC` | Exact Repo 2 Strategy 1 SMC baseline (`4H -> 1H`, OTE/Discount-Premium, Fresh OB+FVG, opposing OB clearance, spread <= 12% SL, NY rollover blackout). |
| **Box 1 (Time Gate)** | `BOX1_KILLZONE` | Box 0 + strict ICT Killzone windows: **London (`12:30–14:30 IST` / `07:00–09:00 UTC`)** & **NY AM (`18:30–20:30 IST` / `13:00–15:00 UTC`)**. |
| **Box 2 (Liquidity Gate)** | `BOX2_INDUCEMENT` | Box 0 + strict **Inducement (IDM)** rule: skips the first internal pullback as retail bait and triggers ONLY after a liquidity sweep beyond that IDM swing into the OB+FVG. |

## Shared Rules Across All 3 Boxes
- **5 Core Pairs:** `GBP/USD`, `EUR/USD`, `USD/JPY`, `GBP/JPY`, `XAU/USD`
- **Dataset:** Same 23-month historical window (`2025-01` → `2026-11`), fetched **once per pair/month** and fed identically to all 3 boxes (saves 66% API credits).
- **Risk Sizing:** Uniform `0.50%` risk per trade (`$50.00` on `$10,000` reference equity).
- **Exit Engine (Method A):** SL untouched until `1:2.0R` (anti-choke) → bank **50% partial at `1:2.0R`**, move SL to **BE**, and trail the remaining 50% runner behind confirmed 3-bar 1H structural swings.
- **Live FTMO Costs:** Live FTMO spreads + **`$5.00/lot` round-turn commission** deducted from every trade in both USD and R.
- **API Quota Shield:** Hard cap at `220` Twelve Data calls/day UTC so Repo 3 live scanner quota is never impacted.

## Where to Upload Each File in Repo 2

| File | Exact Path Inside Repo 2 |
|---|---|
| `tournament_core.py` | Root (`/tournament_core.py`) |
| `tournament_runner.py` | Root (`/tournament_runner.py`) |
| `tournament_scorer.py` | Root (`/tournament_scorer.py`) |
| `test_tournament.py` | Root (`/test_tournament.py`) |
| `ict_tournament.yml` | `.github/workflows/ict_tournament.yml` |
| `README_TOURNAMENT.md` | Root (`/README_TOURNAMENT.md`) |

## Quick Launch Steps (GitHub Mobile / Web)
1. Upload the 5 root files into **Repo 2** root and `ict_tournament.yml` into `.github/workflows/`.
2. Verify Repo 2 Secrets (`Settings → Secrets and variables → Actions`):
   - `TWELVEDATA_API_KEY` (existing)
   - `TELEGRAM_BOT_TOKEN` (your private rotated token)
   - `TELEGRAM_CHAT_ID` (`8527956777` for `@Demon_Vanitas7`)
3. Open **Actions → Repo 2 — 2-Box ICT Tournament → Run workflow** to run your first 2-month test batch (offline unit tests run automatically first at zero API cost).
4. Once the first manual test passes green and pings **`Demon Vanitas`**, uncomment the `schedule` lines inside `.github/workflows/ict_tournament.yml` if you want it to finish all `23/23` months automatically over ~24 hours.
5. **Live Playbook Rule:** Even if Box 1 or Box 2 passes every promotion gate (`>= 30` trades, higher net expectancy & PF >= 1.35, `<=` Box 0 max DD), keep **Repo 3 v3** frozen until your **`20 / 20`** live lock finishes.
