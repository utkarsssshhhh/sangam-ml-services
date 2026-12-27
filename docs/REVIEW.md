# Review of sangam-ml-services

Reviewed on 27 Dec 2026, at commit "added clean comments".

## Verdict

This is a demo backend, not yet a usable product. It is a small Flask API (about 670 lines of Python) that replays old Ganga data at Rishikesh and Haridwar and labels it. The idea is worth a lot: early flood warning and water-quality alerts for the Ganga at Haridwar. Today it predicts nothing real yet: the flood side runs on generated water levels, and the water-quality score is a custom index trained on 92 samples.

## What's in the repo

- 5 Python files: clean_data.py, train_water_quality.py, generate_water_level.py, analytics.py, app.py.
- data/: raw CSVs from government portals (CPCB water quality for Uttarakhand, hourly rainfall telemetry, reservoir levels), plus cleaned/ outputs.
- model/water_quality_model.pkl: a saved scikit-learn model.
- __pycache__/ committed by mistake.
- Missing: README, requirements.txt, tests, licence, .gitignore.

## How it's built

1. clean_data.py keeps two CPCB stations (Ganga at Rishikesh U/S and Haridwar D/S) and one rainfall gauge (Bahadarabad), normalises columns and dates.
2. train_water_quality.py joins physical, chemical and biological readings by station and nearest date (within 30 days), builds a 0-100 quality score from chemical/biological values (average z-score, flipped for pollutants) and trains a RandomForest to predict it from physical readings only.
3. generate_water_level.py creates a daily Ganga level from rainfall (baseline 291.5 m + rain x calibrated sensitivity + noise) and labels it normal / warning (293 m) / danger (294 m) using CWC Haridwar thresholds.
4. analytics.py steps through rows: rolling averages, rate of rise, a straight-line 3-step projection, z-score anomaly flag on the quality score, an event log.
5. app.py (Flask, port 5001): 7 endpoints - predict and replay for water quality and flood risk, analytics tick/reset, health.

## Does it solve a real problem?

The problem is real: Haridwar floods, and Ganga water quality at the ghats matters to pilgrims and to Namami Gange. What holds it back today:

- Flood data is synthetic. The only real water-level file in the repo is for Bhimtal and Naukuchiatal lakes, not the Ganga.
- Flood "prediction" is a threshold check (293 / 294 m), not a forecast.
- The quality score is a custom index, so 50 means "average for these stations in 2018-2021", not safe or unsafe. It doesn't use CPCB bathing criteria.
- Training data is small and old: 92 merged samples from 2018-2021 (about 73 train, 19 test).
- "Live" endpoints replay old CSV rows; nothing reads a live feed yet.

The training script's care about target leakage is good work, and the code is readable.

## Code quality and security

- app.run(debug=True): Flask's debugger lets anyone who can reach the port run code on the server. Turn it off before any deployment.
- CORS open to all sites, no auth, no rate limit.
- No input validation: sending text instead of a number to /api/flood-risk/predict returns a 500. Missing fields are silently filled with medians.
- Global replay cursors are shared by all users and not thread-safe.
- Paths are relative to where you run it, so the app only starts from the repo folder.
- Thresholds 293 / 294 are copied in three files.
- Loading a .pkl runs code, so only load models you trained yourself.

## Changes to make it usable

Must have:
1. Real river levels for Haridwar and upstream stations from CWC / India-WRIS; remove or clearly label the synthetic generator.
2. CPCB bathing criteria (DO, BOD, fecal coliform, pH) as pass/fail per parameter instead of the custom index.
3. More data, time-based train/test split, and a simple baseline to beat.
4. Safe server: debug off, gunicorn, input validation, restricted CORS, API key.
5. README, requirements.txt, .gitignore, licence.

Should have:
6. A real 6-24 hour flood forecast from upstream levels and rainfall.
7. Live ingestion into Postgres instead of CSV replay.
8. Per-session replay if demo mode stays.
9. Tests and a GitHub Action.
10. One config file for thresholds, stations and paths.

Nice to have:
11. Alerts when level crosses warning.
12. Dockerfile and /version endpoint.
13. Model card for each model.

The step-by-step plan for all of this, with what to learn at each step, is in ROADMAP.md.
