"""
FastAPI Backend — Wheat Seed Quality Analyzer
=============================================
Endpoints:
  GET  /              → health check
  POST /predict       → full prediction with score
  POST /predict/raw   → minimal prediction

Wheat Moisture Research-Backed Quality Scale:
  Good       : 7% – 13.9%   → Optimal for storage/germination
  Borderline : 14% – 17%    → Acceptable, monitor closely
  Poor       : > 17%         → Risky, mold/viability loss likely

Score (0–100) is computed from moisture % and ML confidence.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import Optional
import joblib
import numpy as np
import os
import math

# ── Load Model ────────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")

try:
    rf      = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))
    scaler  = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    le      = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
    FEATURES= joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    print("✅ Model loaded successfully")
    print(f"   Features : {FEATURES}")
    print(f"   Classes  : {le.classes_.tolist()}")
except Exception as e:
    raise RuntimeError(f"Could not load model artefacts from {MODEL_DIR}: {e}")

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="🌾 Wheat Seed Quality API",
    description=(
        "Bluetooth-enabled seed moisture analyzer. "
        "Receives microwave attenuation sensor data and predicts wheat seed quality "
        "on a 0–100 scale based on a trained Random Forest model."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Wheat Moisture Thresholds (research-backed) ───────────────────────────────
# Source: GRDC, Stored Grain Australia, MSU Extension
# Good : 7–13.9% | Borderline : 14–17% | Poor : >17%
MOISTURE_OPTIMAL_LOW  = 7.0
MOISTURE_OPTIMAL_HIGH = 13.9
MOISTURE_BORDER_HIGH  = 17.0
MOISTURE_CRITICAL     = 26.0   # max in dataset / real-world upper limit


def compute_quality_score(moisture: float, label: str, confidence: float) -> float:
    """
    Compute a 0–100 quality score based on:
      - Moisture level (primary driver, 70% weight)
      - ML model confidence (30% weight)

    Scoring logic (moisture-based component):
      7.0–10.0 %  → peak range       → 95–100
      10.0–13.9%  → good range       → 75–95
      14.0–17.0%  → borderline range → 40–74
      17.0–22.0%  → poor range       → 10–39
      >22.0 %     → very poor        → 0–9
    """
    m = float(moisture)

    # Moisture score (0–100)
    if m <= MOISTURE_OPTIMAL_LOW:
        # Below 7% is also risky (over-drying)
        over_dry_penalty = max(0, (MOISTURE_OPTIMAL_LOW - m) * 5)
        m_score = max(60, 85 - over_dry_penalty)
    elif m <= 10.0:
        m_score = 95 + 5 * (10.0 - m) / (10.0 - MOISTURE_OPTIMAL_LOW)
    elif m <= MOISTURE_OPTIMAL_HIGH:
        m_score = 75 + 20 * (MOISTURE_OPTIMAL_HIGH - m) / (MOISTURE_OPTIMAL_HIGH - 10.0)
    elif m <= MOISTURE_BORDER_HIGH:
        m_score = 40 + 34 * (MOISTURE_BORDER_HIGH - m) / (MOISTURE_BORDER_HIGH - MOISTURE_OPTIMAL_HIGH)
    elif m <= 22.0:
        m_score = 10 + 29 * (22.0 - m) / (22.0 - MOISTURE_BORDER_HIGH)
    else:
        m_score = max(0, 10 - (m - 22.0) * 2)

    m_score = max(0, min(100, m_score))

    # Confidence score (0–100)
    c_score = confidence * 100

    # Weighted final score
    final = 0.70 * m_score + 0.30 * c_score
    return round(max(0, min(100, final)), 1)


def get_recommendation(label: str, moisture: float, score: float) -> str:
    if label == "Good":
        if moisture < 7:
            return ("Moisture is slightly below optimal. Seeds may be over-dried. "
                    "Safe for storage — maintain current conditions to prevent brittleness.")
        return ("Excellent seed quality! Moisture is in the ideal range (7–14%). "
                "Safe for long-term storage and planting. Maintain cool, dry storage conditions.")
    elif label == "Borderline":
        return (f"Caution: Moisture at {moisture:.1f}% is in the borderline zone (14–17%). "
                "Dry seeds to below 14% before long-term storage. "
                "Monitor temperature closely. Use within 3–6 months.")
    else:
        return (f"⚠️ Poor quality! Moisture at {moisture:.1f}% exceeds safe threshold (>17%). "
                "High risk of mold, fungal growth, and germination failure. "
                "Immediate drying or processing recommended. Do NOT store as-is.")


# ── Schemas ───────────────────────────────────────────────────────────────────
class SensorInput(BaseModel):
    attenuation_db:  float = Field(..., ge=5.0,  le=35.0,  description="Microwave attenuation (dB)")
    signal_strength: float = Field(..., ge=30.0, le=85.0,  description="Received signal strength")
    frequency_mhz:   float = Field(..., ge=2400, le=2500,  description="Microwave frequency (MHz)")
    temperature_c:   float = Field(..., ge=-10,  le=60,    description="Temperature (°C)")
    moisture_percent: float = Field(..., ge=0,   le=40,    description="Estimated moisture (%)")

    class Config:
        json_schema_extra = {
            "example": {
                "attenuation_db": 13.5,
                "signal_strength": 70.2,
                "frequency_mhz": 2450.0,
                "temperature_c": 25.0,
                "moisture_percent": 10.5
            }
        }


class PredictionResponse(BaseModel):
    quality_label:    str
    quality_score:    float          # 0–100
    confidence:       float          # model probability 0–1
    moisture_percent: float
    moisture_category: str
    recommendation:   str
    probabilities:    dict           # {class: prob}
    thresholds: dict                 # research-backed thresholds info


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Wheat Seed Quality API",
        "status": "running",
        "model": "RandomForest (300 estimators)",
        "features": FEATURES,
        "classes": le.classes_.tolist(),
        "moisture_thresholds": {
            "Good": "7–13.9%",
            "Borderline": "14–17%",
            "Poor": ">17%"
        }
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(data: SensorInput):
    """
    Full prediction endpoint.
    Returns quality label, 0-100 score, confidence, and recommendations.
    """
    try:
        X = np.array([[
            data.attenuation_db,
            data.signal_strength,
            data.frequency_mhz,
            data.temperature_c,
            data.moisture_percent,
        ]])
        X_sc  = scaler.transform(X)
        pred  = rf.predict(X_sc)[0]
        proba = rf.predict_proba(X_sc)[0]

        label      = le.inverse_transform([pred])[0]
        confidence = float(proba[pred])
        prob_dict  = {cls: round(float(p), 4) for cls, p in zip(le.classes_, proba)}

        # Moisture category
        m = data.moisture_percent
        if m < 7:
            m_cat = "Under-dried (below 7%)"
        elif m <= 13.9:
            m_cat = "Optimal (7–13.9%)"
        elif m <= 17:
            m_cat = "Borderline (14–17%)"
        elif m <= 22:
            m_cat = "High Risk (17–22%)"
        else:
            m_cat = "Critical (>22%)"

        score = compute_quality_score(m, label, confidence)
        recommendation = get_recommendation(label, m, score)

        return PredictionResponse(
            quality_label=label,
            quality_score=score,
            confidence=round(confidence, 4),
            moisture_percent=round(m, 2),
            moisture_category=m_cat,
            recommendation=recommendation,
            probabilities=prob_dict,
            thresholds={
                "Good":       "7.0% – 13.9%",
                "Borderline": "14.0% – 17.0%",
                "Poor":       "> 17.0%",
                "source":     "GRDC / Stored Grain Australia / MSU Extension"
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/raw", tags=["Prediction"])
def predict_raw(data: SensorInput):
    """Minimal endpoint — returns only label and score."""
    full = predict(data)
    return {"label": full.quality_label, "score": full.quality_score}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
