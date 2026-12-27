# Learning roadmap: Sangam, IRCTC Trip Planner and your own small LLM

Three projects, done in order. Each one builds on the last:

| Project | What you build | What you mainly learn | Rough time |
|---|---|---|---|
| A. Sangam | A real flood and water-quality warning service for the Ganga at Rishikesh and Haridwar | Data pipelines, honest ML evaluation, time-series forecasting, live data, deployment | 5-7 weeks |
| B. IRCTC Trip Planner + ML | Prediction features on a real train trip planner | Collecting your own data, classification and regression, graph search, working in someone else's codebase | 4-6 weeks |
| C. Your own small LLM | A chatbot on your own fine-tuned model, for Sangam and for train trips | Transformers, datasets, LoRA fine-tuning on a GPU, evaluation, serving | 3-5 weeks |

## How to work through this

- Do the steps in order. Every step has **Do**, **Learn** (understand it, don't just copy it) and **Done when** (how you prove it works).
- One branch and one pull request per step. In each PR, write 3-5 lines on what you learned and what surprised you.
- If you can't explain a line of your own code to someone else, the step isn't finished.
- Weekly 30-minute check-in: show what runs, not slides.
- Use AI coding tools to explain and review, not to write code you then can't explain.

---

## Data sources and sensors (used across projects)

### River level and flood
- **Central Water Commission (CWC) and India-WRIS:** river water levels and flood forecast bulletins, including the Haridwar gauge. https://cwc.gov.in/en/water-resources-information-system-wris
- **Google Flood Hub:** the CWC Haridwar gauge with forecasts, useful to compare your own forecast against. https://sites.research.google/floods/l/29.975/78.1875/13/g/CWC_015-HGDDDN

### Water quality
- **CPCB real-time water quality stations on the Ganga:** automatic stations reporting pH, dissolved oxygen, conductivity, turbidity and more every few minutes. https://cpcb.nic.in/ngrba/WQM_overvew.php
- **CPCB and Uttarakhand pollution board lab results:** the monthly manual samples already in this repo. The only source for BOD and fecal coliform.

### Rainfall and weather
- **Uttarakhand rainfall telemetry:** the same source as this repo, extended to upstream stations.
- **Open-Meteo:** free weather API with no key, for past rainfall and forecasts at any coordinate. Easiest place to start.
- **IMD (India Meteorological Department):** gridded rainfall for long history.

### Trains (Project B)
- **Public running-status and schedule pages** (the IRCTC Trip Planner already reads public endpoints). Collect slowly and politely; don't scrape IRCTC's own booking site, which its terms forbid.
- **Your own records:** PNR outcomes you and friends collect over time, stored with consent.

### Your own sensors (ESP32-based, sending over WiFi/MQTT)
- **pH, turbidity, TDS:** DFRobot Gravity series is the usual start.
- **Temperature:** waterproof DS18B20 probe.
- **Water level:** waterproof ultrasonic sensor (JSN-SR04T) above the water.
- **Dissolved oxygen:** much more expensive, add later.
- Cheap sensors cannot measure BOD or fecal coliform. Those come from lab data; your sensors give trends between lab samples.

---

## Project A: Sangam

Goal: turn sangam-ml-services from a replay demo into a working early-warning service.

### Phase 0: Make the repo a real project (2-3 days)

#### Step 0.1: Project basics
- **Do:** add `README.md` (what it does, data sources, how to run), `requirements.txt` with pinned versions, `.gitignore` (remove `__pycache__/` from git), a licence.
- **Learn:** virtual environments (`venv`), dependency pinning, why `__pycache__` should never be committed.
- **Done when:** someone can clone the repo and run it with the README alone, on a fresh machine.

#### Step 0.2: Folder structure and config
- **Do:** move code into a package (`sangam/` with `data/`, `models/`, `api/`), put thresholds (293 m, 294 m), station names and paths in one `config.py` or `.env`. Use paths relative to the file, not to where you run it.
- **Learn:** Python packages and imports, config vs code, `pathlib`.
- **Done when:** the numbers 293/294 appear in exactly one place, and the app starts from any folder.

#### Step 0.3: Safe API
- **Do:** set `debug=False`, run with `gunicorn`, validate every input with `pydantic` (or switch to FastAPI, which does it for you), return 400 for bad input instead of 500, limit CORS to your frontend's address.
- **Learn:** why Flask's debugger lets anyone run code on your server, HTTP status codes, input validation.
- **Done when:** sending `{"water_level_m": "abc"}` returns a clear 400 error, and debug mode is off.

#### Step 0.4: Tests and CI
- **Do:** `pytest` tests for cleaning, risk labels and every endpoint. A GitHub Action that runs them on each pull request.
- **Learn:** unit vs integration tests, Flask test client, GitHub Actions basics.
- **Done when:** a pull request shows green checks, and breaking `label_risk` makes a test fail.

---

### Phase 1: Fix the current ML (1-2 weeks)

The current water-quality model predicts an invented z-score index from 92 samples, and the flood data is synthetic. Fix the foundations before adding anything fancier.

#### Step 1.1: Understand your data first
- **Do:** a notebook `notebooks/01_eda.ipynb` that shows, for each station: how many samples per year, which columns are mostly empty, value ranges, and plots over time.
- **Learn:** exploratory data analysis, missing data patterns, why 92 rows limits what any model can do.
- **Done when:** you can say in one paragraph what data you really have, and its gaps.

#### Step 1.2: Use a real water-quality standard
- **Do:** replace the invented 0-100 score with CPCB Primary Water Quality Criteria for outdoor bathing (Class B): dissolved oxygen 5 mg/l or more, BOD 3 mg/l or less, fecal coliform 500 MPN/100ml or less (desirable), pH 6.5 to 8.5. Return pass or fail per parameter and an overall verdict.
- **Learn:** what each parameter means for health, why a domain standard beats a made-up index.
- **Done when:** the API says which parameter failed and why, with the limit it was checked against.

#### Step 1.3: Get more real data
- **Do:** use every CPCB Ganga station in Uttarakhand (and upstream Uttar Pradesh if useful), not just two. Download from the same government portal. Write the download as a script, not by hand.
- **Learn:** data pipelines, reproducibility, reading data licences.
- **Done when:** one command rebuilds all cleaned data from scratch, and you have several hundred samples or more.

#### Step 1.4: Evaluate honestly
- **Do:** split train and test **by time** (for example, train up to 2022, test on 2023 onward), never randomly. Always compare with a simple baseline (for example, "same as last reading" or "station average"). Report MAE for regression, and precision/recall for pass/fail.
- **Learn:** data leakage in time series, why a random split lies, baselines, which metric fits which question.
- **Done when:** your README states the model's error **and** the baseline's error. If the model doesn't beat the baseline, say so.

#### Step 1.5: Pick the right model for the job
- **Do:** try, in this order: linear/logistic regression, Random Forest, LightGBM. Predict something useful, for example "will fecal coliform exceed 500 at this station next sample?" from season, recent rainfall and recent readings. Keep the simplest model that wins.
- **Learn:** bias vs variance, feature engineering (lags, rolling means, month), feature importance, cross-validation for time series (`TimeSeriesSplit`).
- **Done when:** a short model report (`docs/model_card.md`) says what it predicts, on what data, how accurate, and where it fails.

#### Step 1.6: Replace the synthetic flood levels
- **Do:** get real Ganga water levels for Haridwar and upstream stations (Rishikesh, Devprayag) from India-WRIS / CWC. Delete `generate_water_level.py`, or keep it clearly labelled as a simulator for demos only.
- **Learn:** where Indian hydrology data lives, hourly vs daily data, joining time series from different sources.
- **Done when:** the flood endpoint uses real measured levels.

#### Step 1.7: Actual flood forecasting
- **Do:** predict Haridwar level 6, 12 and 24 hours ahead from upstream levels and upstream rainfall. Start with the baseline "level stays the same", then LightGBM with lag features.
- **Learn:** forecasting horizons, lag features, why upstream readings carry the signal (travel time of water).
- **Done when:** for the 24-hour forecast you report error against the baseline, and how many real warning-level days you caught vs missed.

---

### Phase 2: Live data (1-2 weeks)

#### Step 2.1: Collector
- **Do:** a scheduled job (cron, or a Render cron job) that fetches new readings every 15-60 minutes and stores them unchanged in Postgres (TimescaleDB if possible). Optional: an ESP32 with pH, turbidity, TDS and an ultrasonic level sensor sending over MQTT.
- **Learn:** scheduling, idempotent inserts (no duplicates), time-series databases, MQTT basics.
- **Done when:** the database grows on its own for a week with no gaps you didn't expect.

#### Step 2.2: Cleaning in production
- **Do:** resample to fixed steps, fill short gaps, flag stuck or out-of-range sensors.
- **Learn:** sensor faults, data quality checks.
- **Done when:** a deliberately bad reading is flagged, not used.

#### Step 2.3: Save predictions, score them later
- **Do:** store every prediction with a timestamp. When the true value arrives (the level 24 hours later), compute the error.
- **Learn:** online evaluation, delayed labels.
- **Done when:** a dashboard or endpoint shows last week's live accuracy.

#### Step 2.4: Weekly retraining
- **Do:** retrain on all data up to last week, test on last week, replace the live model only if it beats the current one and the baseline. Version every model file.
- **Learn:** MLOps basics, model versioning, drift.
- **Done when:** retraining runs on its own and logs whether the model was replaced.

---

## Project B: Add ML to the IRCTC Trip Planner

The IRCTC Trip Planner is a read-only Python MCP server (FastMCP) that looks up trains from public sources and runs on Render. You'll work in someone else's codebase, so the first rule is: read before you change.

### Phase B0: Learn the codebase (3-4 days)

#### Step B0.1: Run it locally
- **Do:** clone, set up, run it and its tests. Write down every command you needed that wasn't in the README, and add them.
- **Learn:** MCP (Model Context Protocol), FastMCP, how an LLM calls tools.
- **Done when:** a PR that improves the README so the next person runs it in one go.

#### Step B0.2: Map the code
- **Do:** draw a diagram of the data sources, tools and how a request flows. Put it in `docs/architecture.md`.
- **Learn:** reading unfamiliar code, pluggable data sources (adapter pattern).
- **Done when:** the owner agrees the diagram is right.

### Phase B1: Alternate routes (1 week, no ML)

#### Step B1.1: Two-train journeys
- **Do:** when no direct train fits, find routes with one change, with a safe connection gap (for example at least 90 minutes) and total time limits.
- **Learn:** graphs, BFS/Dijkstra, time-expanded networks, caching.
- **Done when:** tests cover a route with a change, and the tool explains why it picked each option.

### Phase B2: Collect data (start early, runs in the background)

#### Step B2.1: A polite collector
- **Do:** a scheduled job that records train running status (scheduled vs actual time at each station) for a fixed set of trains, a few times a day, into Postgres. Low request rate, caching, retries with back-off.
- **Learn:** responsible data collection, rate limits, schema design, idempotent inserts.
- **Done when:** a month of data for 20-50 trains, with a data dictionary in `docs/data.md`.

### Phase B3: Delay prediction (1-2 weeks)

#### Step B3.1: Predict arrival delay
- **Do:** predict delay at a destination station from: train, day of week, month, departure delay, delay at earlier stations, season (fog in winter). Baseline: "same as average delay for this train". Then LightGBM.
- **Learn:** regression, lag features, time-based splits, MAE vs RMSE.
- **Done when:** a model card with error against the baseline, and a tool `predict_delay` in the planner that says how sure it is.

### Phase B4: Waitlist confirmation chance (data-dependent)

#### Step B4.1: Only if you can get enough honest data
- **Do:** with collected PNR outcomes (train, class, quota, WL number, days before travel, final status), predict confirm / RAC / not confirmed. Baseline: a simple rule on WL number and days left.
- **Learn:** classification, class imbalance, calibrated probabilities, why you report a probability, not a promise.
- **Done when:** precision, recall and calibration on held-out later dates. If data is too thin, write up why and stop. That's a valid result.

### Phase B5: Plain-language search (link to Project C)
- **Do:** let users type "3AC Delhi to Haridwar Friday night under 1500" and turn it into a structured search. First with an existing LLM, later with your own model from Project C.
- **Done when:** a test set of 100 queries with expected searches, and the accuracy reported.

---

## Project C: Train your own small LLM and use it as a chatbot

Goal: one chatbot that answers Sangam questions ("Is it safe to bathe at Har Ki Pauri today?", "Is the river rising?") and train questions ("Cheapest sleeper to Haridwar tomorrow night"), running on a model you fine-tuned yourself.

### Phase C0: Understand transformers (1 week)

#### Step C0.1: Build a tiny one from scratch
- **Do:** follow nanoGPT / "Let's build GPT" and train a tiny character-level model on Colab's free GPU (T4) on some Hindi or railway text.
- **Learn:** tokens, embeddings, attention, loss curves, why bigger models need far more compute.
- **Done when:** you can explain attention on a whiteboard, and you've seen your model overfit.
- **Note:** training a useful chatbot from scratch isn't possible on free Colab. From here on you fine-tune an existing small model.

### Phase C1: Chatbot with an existing model first (1 week)

#### Step C1.1: Tool-calling bot
- **Do:** build the chat with a hosted or open model that calls your APIs as tools: `get_latest_quality`, `get_flood_forecast` (Sangam), `search_trains`, `predict_delay` (IRCTC). The model never invents numbers; every number comes from a tool.
- **Learn:** function calling, system prompts, grounding, refusing when data is missing.
- **Done when:** 50 test questions answered with every number traceable to a tool call.

### Phase C2: Build the dataset (1 week)

#### Step C2.1: Question to tool-call pairs
- **Do:** 1,500-3,000 examples of user message → correct tool call as JSON, in English, Hindi and Hinglish, covering both projects. Mix hand-written examples with ones generated by a larger model and checked by you. Keep 15% aside as a test set that you never train on.
- **Learn:** dataset design, deduplication, label quality, why data matters more than model size.
- **Done when:** the dataset and a short `DATASET.md` are in the repo.

### Phase C3: Fine-tune on a GPU (1 week)

#### Step C3.1: LoRA fine-tune
- **Do:** on Colab (free T4, about 15 GB GPU memory), fine-tune a small open model such as Qwen2.5 0.5B or 1.5B, or Llama 3.2 1B, with LoRA using Unsloth or Hugging Face PEFT. Log every run (learning rate, epochs, loss).
- **Learn:** LoRA and QLoRA, learning rate, epochs, overfitting, GPU memory limits, experiment tracking.
- **Done when:** on the held-out test set you report exact-match accuracy of the JSON tool call, compared with the model from C1.

### Phase C4: Serve it (3-4 days)

#### Step C4.1: Run your own model
- **Do:** merge the LoRA weights, quantise to GGUF, serve with llama.cpp or Ollama, and plug it into the chatbot from C1 in place of the hosted model.
- **Learn:** quantisation, latency, memory, cost per request.
- **Done when:** the chatbot runs end to end on your model, and the README states its speed and accuracy.

---

## What to show at the end

- Each repo has a README with a system diagram and one-command setup.
- A model card for every model, with honest numbers against a simple baseline.
- A short write-up or video per project: the problem, what worked, what didn't, what you'd do next. This is your portfolio.
