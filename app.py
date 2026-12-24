
from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
import joblib
from pathlib import Path
from analytics import AnalyticsStream

app = Flask(__name__)
# Enable cross-origin requests from frontend
CORS(app)

DATA_DIR = Path("data/cleaned")
MODEL_DIR = Path("model")

# CWC Haridwar flood thresholds (meters)
WARNING_LEVEL = 293.0
DANGER_LEVEL = 294.0

# Load trained model and cleaned replay datasets at startup
print("Loading water quality model...")
wq_bundle = joblib.load(MODEL_DIR / "water_quality_model.pkl")
wq_model = wq_bundle["model"]
wq_feature_cols = wq_bundle["feature_cols"]
print(f"  Water quality model expects features: {wq_feature_cols}")

print("Loading datasets for replay...")
wq_data = pd.read_csv(DATA_DIR / "water_quality_merged.csv")
flood_data = pd.read_csv(DATA_DIR / "water_level_synthetic.csv")
print(f"  water_quality_merged: {len(wq_data)} rows")
print(f"  water_level_synthetic: {len(flood_data)} rows")

analytics = AnalyticsStream(flood_data, wq_data, wq_model, wq_feature_cols)

# In-memory replay cursors
_wq_index = {"i": 0}
_flood_index = {"i": 0}


# Water quality endpoints

@app.route("/api/water-quality/predict", methods=["POST"])
def predict_water_quality():
    """Predict water quality score from physical sensor readings, imputing missing values with medians."""
    payload = request.get_json(force=True) or {}
    row = {}
    for col in wq_feature_cols:
        row[col] = payload.get(col, wq_data[col].median() if col in wq_data.columns else 0)
    X = pd.DataFrame([row])[wq_feature_cols]
    score = float(wq_model.predict(X)[0])
    return jsonify({
        "quality_score": round(score, 2),
        "inputs_used": row,
    })


@app.route("/api/water-quality/replay", methods=["GET"])
def replay_water_quality():
    """Returns the next historical row each time it's called, cycling around."""
    i = _wq_index["i"] % len(wq_data)
    row = wq_data.iloc[i]

    # Impute missing sensor values with training medians before inference
    filled_row = row[wq_feature_cols].fillna(wq_data[wq_feature_cols].median())
    X = pd.DataFrame([filled_row])
    score = float(wq_model.predict(X)[0])

    _wq_index["i"] += 1
    return jsonify({
        "index": i,
        "date": str(row.get("data_acquisition_time", row.get("date", ""))),
        "physical_readings": {c: round(float(filled_row[c]), 2) for c in wq_feature_cols},
        "predicted_quality_score": round(score, 2),
    })


# Flood risk endpoints

def label_risk(level: float) -> str:
    if level >= DANGER_LEVEL:
        return "danger"
    elif level >= WARNING_LEVEL:
        return "warning"
    return "normal"


@app.route("/api/flood-risk/predict", methods=["POST"])
def predict_flood_risk():
    """Classify flood risk level using CWC thresholds."""
    payload = request.get_json(force=True) or {}
    level = float(payload.get("water_level_m", 0))
    return jsonify({
        "water_level_m": level,
        "risk_label": label_risk(level),
        "thresholds": {"warning": WARNING_LEVEL, "danger": DANGER_LEVEL},
    })


@app.route("/api/flood-risk/replay", methods=["GET"])
def replay_flood_risk():
    """Returns the next historical (synthetic) row each time it's called."""
    i = _flood_index["i"] % len(flood_data)
    row = flood_data.iloc[i]
    _flood_index["i"] += 1
    return jsonify({
        "index": i,
        "date": str(row["date"]),
        "rainfall_mm": float(row["rainfall_mm"]),
        "water_level_m": round(float(row["water_level_m"]), 2),
        "risk_label": row["risk_label"],
        "thresholds": {"warning": WARNING_LEVEL, "danger": DANGER_LEVEL},
    })


# Analytics streaming endpoints

@app.route("/api/analytics/tick", methods=["GET"])
def analytics_tick():
    return jsonify(analytics.next_tick())

@app.route("/api/analytics/reset", methods=["POST"])
def analytics_reset():
    analytics.reset()
    return jsonify({"status": "reset"})


# Health check

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5001)