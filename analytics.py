import time
from collections import deque
import numpy as np
import pandas as pd

# CWC Haridwar flood thresholds (meters)
WARNING, DANGER = 293.0, 294.0
# Rolling window lengths and anomaly z-score cutoff
FLOOD_WIN, WQ_WIN, Z_LIMIT = 7, 30, 2.0

class AnalyticsStream:
    def __init__(self, flood_df, wq_df, model, cols):
        self.flood = flood_df.reset_index(drop=True)
        self.wq = wq_df.reset_index(drop=True)
        self.model, self.cols = model, cols
        self.medians = wq_df[cols].median().fillna(0.0)
        self.reset()

    def reset(self):
        self.tick = 0
        self.levels = deque(maxlen=FLOOD_WIN)
        self.rain = deque(maxlen=FLOOD_WIN)
        self.scores = deque(maxlen=WQ_WIN)
        self.events = deque(maxlen=15)
        self.counts = {"normal": 0, "warning": 0, "danger": 0, "anomalies": 0}
        self.prev_label = None

    def next_tick(self):
        t0 = time.perf_counter()
        i = self.tick
        # Compute rolling flood metrics and linear projection
        f = self.flood.iloc[i % len(self.flood)]
        level, rain, label = float(f["water_level_m"]), float(f["rainfall_mm"]), str(f["risk_label"])
        prev = self.levels[-1] if self.levels else level
        self.levels.append(level); self.rain.append(rain)
        rate = level - prev
        proj3, steps_to_warn = None, None
        if len(self.levels) >= 3:
            slope = float(np.polyfit(np.arange(len(self.levels)), np.array(self.levels), 1)[0])
            proj3 = level + 3 * slope
            if level < WARNING and slope > 0:
                steps_to_warn = round((WARNING - level) / slope, 1)
        self.counts[label] += 1
        if self.prev_label and label != self.prev_label:
            self.events.appendleft({"tick": i, "type": "risk_change", "severity": label,
                "message": f"Risk changed {self.prev_label} -> {label} at {level:.2f} m"})
        self.prev_label = label
        # Predict water quality score and flag z-score anomalies
        w = self.wq.iloc[i % len(self.wq)]
        row = w[self.cols].astype(float).fillna(self.medians).fillna(0.0)
        score = float(self.model.predict(pd.DataFrame([row])[self.cols])[0])
        z, anomaly = 0.0, False
        if len(self.scores) >= 5:
            mu, sd = float(np.mean(self.scores)), float(np.std(self.scores))
            z = (score - mu) / sd if sd > 0 else 0.0
            anomaly = abs(z) > Z_LIMIT
        self.scores.append(score)
        trend = "stable"
        if len(self.scores) >= 6:
            sl = float(np.polyfit(np.arange(len(self.scores)), np.array(self.scores), 1)[0])
            trend = "improving" if sl > 0.3 else "declining" if sl < -0.3 else "stable"
        if anomaly:
            self.counts["anomalies"] += 1
            self.events.appendleft({"tick": i, "type": "quality_anomaly", "severity": "warning",
                "message": f"Quality score {score:.1f} deviates from recent mean (z = {z:.2f})"})
        self.tick += 1

        date_wq = str(w["data_acquisition_time"]) if "data_acquisition_time" in w and pd.notna(w["data_acquisition_time"]) else str(w["date"]) if "date" in w and pd.notna(w["date"]) else ""

        return {
            "tick": i,
            "processing_ms": round((time.perf_counter() - t0) * 1000, 2),
            "flood": {"date": str(f["date"]), "water_level_m": round(level, 2),
                      "rainfall_mm": round(rain, 2), "risk_label": label,
                      "rate_of_rise": round(rate, 3),
                      "rolling_mean_level": round(float(np.mean(self.levels)), 2),
                      "rolling_max_level": round(float(np.max(self.levels)), 2),
                      "rain_total_window": round(float(np.sum(self.rain)), 1),
                      "projected_level_3": None if proj3 is None else round(proj3, 2),
                      "ticks_to_warning": steps_to_warn},
            "quality": {"date": date_wq,
                        "score": round(score, 2), "rolling_mean": round(float(np.mean(self.scores)), 2),
                        "z_score": round(z, 2), "anomaly": bool(anomaly), "trend": trend,
                        "readings": {c: round(float(row[c]), 2) if pd.notna(row[c]) else 0.0 for c in self.cols}},
            "counters": dict(self.counts),
            "events": list(self.events),
        }
