# 🌾 SeedGuard AI — Wheat Seed Quality Analyzer

A full-stack AI application that analyzes wheat seed quality from Bluetooth microwave attenuation sensor data. Built with **FastAPI**, **Streamlit**, and a **Random Forest** ML model trained on real sensor readings.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.135-green?logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange?logo=scikit-learn)

---

## 📡 How It Works

A **Bluetooth BLE sensor** measures microwave attenuation through a wheat seed sample. The readings are sent to the FastAPI backend, which runs them through a trained Random Forest model and returns:

- **Quality Label**: Good / Borderline / Poor
- **Quality Score**: 0–100 (research-backed scale)
- **Recommendation**: Actionable advice for storage/processing

---

## 🌡️ Moisture Quality Thresholds (Research-Backed)

| Moisture Range | Quality     | Notes                                      |
|----------------|-------------|--------------------------------------------|
| 7% – 13.9%     | ✅ Good      | Ideal for long-term storage & germination  |
| 14% – 17%      | ⚠️ Borderline | Use within 3–6 months, monitor temperature |
| > 17%          | ❌ Poor      | High mold/viability risk — dry immediately |

> **Sources:** GRDC · Stored Grain Australia · MSU Extension

---

## 🧠 ML Model

- **Algorithm:** Random Forest (300 estimators, class-balanced)
- **Input Features:** `attenuation_db`, `signal_strength`, `frequency_mhz`, `temperature_c`, `moisture_percent`
- **Output:** Multiclass classification (Good / Borderline / Poor)
- **Dataset:** 1,400 labeled wheat seed sensor readings

### Scoring Formula (0–100)
```
Score = 0.70 × moisture_score + 0.30 × model_confidence
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/seedMoisture.git
cd seedMoisture
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train_model.py
```

### 4. Start the FastAPI backend (Terminal 1)
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Start the Streamlit frontend (Terminal 2)
```bash
streamlit run app.py
```

- **App:** http://localhost:8501
- **API Docs (Swagger):** http://localhost:8000/docs

---

## 📁 Project Structure

```
seedMoisture/
├── wheat_seed_quality_dataset.csv  # Training dataset (1400 rows)
├── train_model.py                  # ML training script
├── api.py                          # FastAPI backend
├── app.py                          # Streamlit frontend
├── requirements.txt
├── model/                          # Saved model artefacts (after training)
│   ├── rf_model.joblib
│   ├── scaler.joblib
│   ├── label_encoder.joblib
│   └── feature_names.joblib
└── plots/                          # Training visualizations
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── moisture_distribution.png
```

---

## 🖥️ App Modes

| Mode | Description |
|------|-------------|
| 📱 Bluetooth Demo | Simulates BLE sensor readings with realistic noise |
| ✏️ Manual Entry | Input sensor values manually via sliders |
| 📊 Batch Analysis | Run 10–200 readings and visualize trends |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Health check & model info |
| `POST` | `/predict` | Full prediction with score & recommendation |
| `POST` | `/predict/raw` | Minimal — label + score only |

### Example Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "attenuation_db": 13.5,
    "signal_strength": 70.2,
    "frequency_mhz": 2450.0,
    "temperature_c": 25.0,
    "moisture_percent": 10.5
  }'
```

---

## 📄 License

MIT License
