"""
Streamlit Frontend — Wheat Seed Quality Analyzer
=================================================
A premium, dark-themed dashboard for:
  • Manual sensor input
  • Bluetooth device simulation (demo mode)
  • Real-time quality prediction (0–100 score)
  • Detailed analytics and charts
"""

import streamlit as st
import requests
import json
import time
import math
import random
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌾 SeedGuard AI — Wheat Quality Analyzer",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Import fonts */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

  /* Root variables */
  :root {
    --good-color:   #00CC88;
    --border-color: #FFAA00;
    --poor-color:   #FF4444;
    --bg-dark:      #0D1117;
    --bg-card:      #161B22;
    --bg-card2:     #1C2333;
    --text-primary: #E6EDF3;
    --text-muted:   #8B949E;
    --accent:       #58A6FF;
    --accent2:      #79C0FF;
  }

  /* Page background */
  .stApp { background: #0D1117; }
  .main .block-container { padding: 1rem 2rem; max-width: 1400px; }

  /* Global font */
  html, body, .stApp * {
    font-family: 'Inter', sans-serif;
    color: #E6EDF3;
  }

  /* Hide default streamlit elements */
  #MainMenu, footer, header { visibility: hidden; }

  /* Header */
  .app-header {
    background: linear-gradient(135deg, #161B22 0%, #1C2333 50%, #0D1117 100%);
    border: 1px solid #30363D;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
  }
  .app-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 40%, rgba(88,166,255,0.08) 0%, transparent 50%),
                radial-gradient(circle at 70% 60%, rgba(0,204,136,0.06) 0%, transparent 50%);
    pointer-events: none;
  }
  .app-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #58A6FF, #00CC88);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
  }
  .app-subtitle {
    color: #8B949E;
    font-size: 1rem;
    margin: 0.4rem 0 0;
    font-weight: 400;
  }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #161B22, #1C2333);
    border: 1px solid #30363D;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    text-align: center;
    transition: border-color 0.3s, transform 0.2s;
  }
  .metric-card:hover { border-color: #58A6FF; transform: translateY(-2px); }
  .metric-label { color: #8B949E; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.4rem; }
  .metric-value { font-size: 1.8rem; font-weight: 700; font-family: 'Space Grotesk', sans-serif; }

  /* Quality badge */
  .quality-badge {
    display: inline-block;
    padding: 0.5rem 1.5rem;
    border-radius: 50px;
    font-weight: 700;
    font-size: 1.1rem;
    letter-spacing: 0.05em;
  }
  .badge-good       { background: rgba(0,204,136,0.15); color: #00CC88; border: 1px solid #00CC88; }
  .badge-borderline { background: rgba(255,170,0,0.15);  color: #FFAA00; border: 1px solid #FFAA00; }
  .badge-poor       { background: rgba(255,68,68,0.15);  color: #FF4444; border: 1px solid #FF4444; }

  /* Info box */
  .info-box {
    background: rgba(88,166,255,0.08);
    border: 1px solid rgba(88,166,255,0.3);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
    font-size: 0.92rem;
    line-height: 1.6;
  }
  .warn-box {
    background: rgba(255,170,0,0.08);
    border: 1px solid rgba(255,170,0,0.3);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
    font-size: 0.92rem;
    line-height: 1.6;
  }
  .error-box {
    background: rgba(255,68,68,0.08);
    border: 1px solid rgba(255,68,68,0.3);
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin: 0.75rem 0;
    font-size: 0.92rem;
    line-height: 1.6;
  }

  /* Section header */
  .section-header {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #E6EDF3;
    border-left: 3px solid #58A6FF;
    padding-left: 0.75rem;
    margin: 1rem 0 0.75rem;
  }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: #161B22;
    border-right: 1px solid #30363D;
  }
  [data-testid="stSidebar"] .stMarkdown { color: #E6EDF3; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #238636, #2EA043);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-size: 1rem;
    padding: 0.6rem 2rem;
    transition: all 0.2s;
    width: 100%;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #2EA043, #3FB950);
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(46,160,67,0.4);
  }

  /* Sliders */
  .stSlider [data-baseweb="slider"] { margin-top: 0.25rem; }

  /* Input fields */
  .stNumberInput input, .stTextInput input {
    background: #1C2333 !important;
    border: 1px solid #30363D !important;
    border-radius: 8px !important;
    color: #E6EDF3 !important;
  }

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] { background: #161B22; border-radius: 10px; }
  .stTabs [data-baseweb="tab"] { color: #8B949E; font-weight: 500; }
  .stTabs [aria-selected="true"] { color: #58A6FF !important; border-bottom-color: #58A6FF !important; }

  /* Score ring container */
  .score-container {
    text-align: center;
    padding: 1rem;
  }
</style>
""", unsafe_allow_html=True)


# ── Utility Functions ─────────────────────────────────────────────────────────
def check_api_health():
    try:
        r = requests.get(f"{API_URL}/", timeout=3)
        return r.status_code == 200
    except:
        return False


def call_api(data: dict):
    try:
        r = requests.post(f"{API_URL}/predict", json=data, timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot reach the API server. Make sure `python api.py` is running on port 8000."
    except Exception as e:
        return None, f"❌ API error: {str(e)}"


def make_gauge(score: float, label: str):
    color = "#00CC88" if label == "Good" else "#FFAA00" if label == "Borderline" else "#FF4444"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "/100", "font": {"size": 28, "color": color, "family": "Space Grotesk"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8B949E",
                     "tickfont": {"color": "#8B949E", "size": 11}},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "#1C2333",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "rgba(255,68,68,0.15)"},
                {"range": [40, 65], "color": "rgba(255,170,0,0.12)"},
                {"range": [65,100], "color": "rgba(0,204,136,0.12)"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.85,
                "value": score
            }
        },
        title={"text": f"Quality Score", "font": {"color": "#8B949E", "size": 13}}
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E6EDF3"},
        height=240,
        margin=dict(t=40, b=10, l=20, r=20)
    )
    return fig


def make_probability_chart(probs: dict):
    labels = list(probs.keys())
    values = [v * 100 for v in probs.values()]
    colors = {"Borderline": "#FFAA00", "Good": "#00CC88", "Poor": "#FF4444"}
    bar_colors = [colors.get(l, "#58A6FF") for l in labels]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=bar_colors,
        marker_line_width=0,
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        textfont={"color": "#E6EDF3", "size": 13, "family": "Space Grotesk"},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis={"range": [0, 115], "showgrid": False, "showticklabels": False},
        xaxis={"showgrid": False, "tickfont": {"color": "#E6EDF3", "size": 13}},
        title_text="Model Confidence per Class",
        title_font={"color": "#8B949E", "size": 13},
        height=220,
        margin=dict(t=40, b=10, l=10, r=10),
        showlegend=False,
    )
    return fig


def make_moisture_gauge(moisture: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=moisture,
        number={"suffix": "%", "font": {"size": 24, "color": "#79C0FF", "family": "Space Grotesk"}},
        gauge={
            "axis": {"range": [0, 30], "tickcolor": "#8B949E",
                     "tickvals": [0, 7, 14, 17, 22, 30],
                     "ticktext": ["0", "7", "14", "17", "22", "30"],
                     "tickfont": {"color": "#8B949E", "size": 10}},
            "bar": {"color": "#79C0FF", "thickness": 0.25},
            "bgcolor": "#1C2333",
            "borderwidth": 0,
            "steps": [
                {"range": [0,    7],   "color": "rgba(255,170,0,0.10)"},
                {"range": [7,   14],   "color": "rgba(0,204,136,0.15)"},
                {"range": [14,  17],   "color": "rgba(255,170,0,0.15)"},
                {"range": [17,  30],   "color": "rgba(255,68,68,0.15)"},
            ],
        },
        title={"text": "Moisture Level", "font": {"color": "#8B949E", "size": 12}}
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=200,
        margin=dict(t=40, b=10, l=10, r=10)
    )
    return fig


def simulate_bluetooth_reading():
    """Simulate a realistic Bluetooth sensor reading for demo mode."""
    # Pick a scenario with weighted probability
    scenario = random.choices(
        ["good", "borderline", "poor"],
        weights=[0.60, 0.25, 0.15]
    )[0]
    if scenario == "good":
        moisture = random.uniform(7.5, 13.5)
    elif scenario == "borderline":
        moisture = random.uniform(14.1, 16.8)
    else:
        moisture = random.uniform(17.5, 25.0)

    attenuation = 8.0 + moisture * 0.78 + random.gauss(0, 0.4)
    signal      = 82 - attenuation * 1.6 + random.gauss(0, 0.8)
    frequency   = random.uniform(2420, 2475)
    temperature = random.uniform(10, 40)

    return {
        "attenuation_db":  round(attenuation, 2),
        "signal_strength": round(signal, 2),
        "frequency_mhz":   round(frequency, 1),
        "temperature_c":   round(temperature, 1),
        "moisture_percent": round(moisture, 2),
    }


# ── Session State ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "bt_running" not in st.session_state:
    st.session_state.bt_running = False


# ── App Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
  <p class="app-title">🌾 SeedGuard AI</p>
  <p class="app-subtitle">
    Wheat Seed Quality Analyzer &nbsp;|&nbsp; Bluetooth Microwave Attenuation Sensor &nbsp;|&nbsp;
    Powered by Random Forest ML
  </p>
</div>
""", unsafe_allow_html=True)

# API status banner
api_ok = check_api_health()
if api_ok:
    st.markdown('<div class="info-box">✅ <strong>API Connected</strong> — FastAPI backend is running on port 8000</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="error-box">⚠️ <strong>API Offline</strong> — Start the backend: <code>python api.py</code> (port 8000 must be running)</div>', unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛰️ Input Mode")
    mode = st.radio(
        "Select input source:",
        ["📱 Bluetooth Demo", "✏️ Manual Entry", "📊 Batch Analysis"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📡 Wheat Moisture Thresholds")
    st.markdown("""
    | Range | Quality |
    |-------|---------|
    | 7% – 13.9% | ✅ Good |
    | 14% – 17%  | ⚠️ Borderline |
    | > 17%      | ❌ Poor |

    *Source: GRDC / Stored Grain Australia / MSU Extension*
    """)

    st.markdown("---")
    st.markdown("### 🔬 How Scoring Works")
    st.markdown("""
    **Score (0–100)** combines:
    - **70%** Moisture level
    - **30%** ML confidence

    Peak score (95–100) → 7–10% moisture
    """)

    st.markdown("---")
    st.markdown("### 📈 Session Stats")
    total = len(st.session_state.history)
    if total > 0:
        labels = [h["quality_label"] for h in st.session_state.history]
        good_c = labels.count("Good")
        bord_c = labels.count("Borderline")
        poor_c = labels.count("Poor")
        st.metric("Total Readings", total)
        c1, c2, c3 = st.columns(3)
        c1.metric("Good",  good_c, delta=None)
        c2.metric("Border",bord_c, delta=None)
        c3.metric("Poor",  poor_c, delta=None)
        avg_score = np.mean([h["quality_score"] for h in st.session_state.history])
        st.metric("Avg Score", f"{avg_score:.1f}/100")
    else:
        st.caption("No readings yet.")

    if total > 0:
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  MODE 1: BLUETOOTH DEMO
# ═══════════════════════════════════════════════════════════════════════════════
if mode == "📱 Bluetooth Demo":
    st.markdown('<div class="section-header">📱 Bluetooth Sensor Interface</div>', unsafe_allow_html=True)

    col_bt, col_info = st.columns([1, 2])

    with col_bt:
        st.markdown("""
        <div style="background:#161B22;border:1px solid #30363D;border-radius:12px;padding:1.5rem;text-align:center;">
          <div style="font-size:3rem;margin-bottom:0.5rem;">📡</div>
          <div style="font-weight:600;font-size:1rem;color:#58A6FF;">BLE Sensor Device</div>
          <div style="color:#8B949E;font-size:0.85rem;margin-top:0.25rem;">SeedGuard-BT v2.1</div>
          <div style="margin-top:1rem;">
            <span style="background:rgba(0,204,136,0.15);color:#00CC88;border:1px solid #00CC88;
                         border-radius:50px;padding:0.2rem 0.8rem;font-size:0.8rem;">
              ● CONNECTED
            </span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")

        n_readings = st.slider("Number of readings", 1, 10, 1)
        delay_ms   = st.slider("Delay between readings (s)", 0, 3, 1)

        if st.button("🔵 Scan & Analyze"):
            if not api_ok:
                st.error("API is not running. Start `python api.py` first.")
            else:
                progress = st.progress(0, text="Scanning…")
                for i in range(n_readings):
                    sensor_data = simulate_bluetooth_reading()
                    result, err = call_api(sensor_data)
                    if err:
                        st.error(err)
                        break
                    result["sensor_input"] = sensor_data
                    result["timestamp"] = pd.Timestamp.now().strftime("%H:%M:%S")
                    st.session_state.history.append(result)
                    st.session_state.last_result = result
                    progress.progress((i+1)/n_readings, text=f"Reading {i+1}/{n_readings}")
                    if delay_ms > 0 and i < n_readings - 1:
                        time.sleep(delay_ms)
                progress.empty()
                st.success(f"✅ {n_readings} reading(s) analyzed!")

    with col_info:
        if st.session_state.last_result:
            r = st.session_state.last_result
            label = r["quality_label"]
            score = r["quality_score"]
            badge_cls = f"badge-{label.lower()}"

            st.markdown(f"""
            <div style="background:#161B22;border:1px solid #30363D;border-radius:12px;padding:1.5rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem;">
                <span style="font-weight:700;font-size:1.1rem;">Latest Result</span>
                <span style="color:#8B949E;font-size:0.8rem;">{r.get('timestamp','')}</span>
              </div>
              <div style="text-align:center;margin-bottom:1rem;">
                <span class="quality-badge {badge_cls}">{label.upper()}</span>
              </div>
            </div>
            """, unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(make_gauge(score, label), use_container_width=True, key="bt_gauge")
            with c2:
                st.plotly_chart(make_moisture_gauge(r["moisture_percent"]), use_container_width=True, key="bt_moisture")

            st.plotly_chart(make_probability_chart(r["probabilities"]), use_container_width=True, key="bt_prob")

            # Recommendation
            box_class = "info-box" if label == "Good" else "warn-box" if label == "Borderline" else "error-box"
            st.markdown(f'<div class="{box_class}">💬 {r["recommendation"]}</div>', unsafe_allow_html=True)

            # Raw sensor data
            with st.expander("📡 Raw Sensor Data"):
                inp = r["sensor_input"]
                cols = st.columns(5)
                fields = [
                    ("Attenuation", f'{inp["attenuation_db"]:.2f} dB'),
                    ("Signal",      f'{inp["signal_strength"]:.2f}'),
                    ("Frequency",   f'{inp["frequency_mhz"]:.1f} MHz'),
                    ("Temp",        f'{inp["temperature_c"]:.1f} °C'),
                    ("Moisture",    f'{inp["moisture_percent"]:.2f}%'),
                ]
                for col, (k, v) in zip(cols, fields):
                    col.metric(k, v)
        else:
            st.markdown("""
            <div style="background:#161B22;border:1px dashed #30363D;border-radius:12px;
                        padding:3rem;text-align:center;color:#8B949E;">
              <div style="font-size:2.5rem;margin-bottom:0.75rem;">🔍</div>
              <div>Press <strong style="color:#58A6FF;">"Scan & Analyze"</strong> to get seed quality reading</div>
            </div>
            """, unsafe_allow_html=True)

    # History table
    if len(st.session_state.history) > 1:
        st.markdown('<div class="section-header">📋 Reading History</div>', unsafe_allow_html=True)
        hist_df = pd.DataFrame([{
            "Time":          h.get("timestamp", ""),
            "Quality":       h["quality_label"],
            "Score":         h["quality_score"],
            "Moisture (%)":  h["moisture_percent"],
            "Confidence (%)":f'{h["confidence"]*100:.1f}',
            "Category":      h["moisture_category"],
        } for h in st.session_state.history])
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODE 2: MANUAL ENTRY
# ═══════════════════════════════════════════════════════════════════════════════
elif mode == "✏️ Manual Entry":
    st.markdown('<div class="section-header">✏️ Manual Sensor Data Input</div>', unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1])

    with col_form:
        st.markdown("**Sensor Parameters**")
        with st.form("manual_form"):
            moisture    = st.slider("💧 Moisture Content (%)",     4.0, 30.0, 11.0, 0.1,
                                     help="Primary quality indicator. Ideal: 7–14%")
            attenuation = st.slider("📶 Attenuation (dB)",          8.0, 30.0, 13.5, 0.1,
                                     help="Microwave signal attenuation through seed sample")
            signal      = st.slider("📡 Signal Strength",          35.0, 82.0, 70.0, 0.5,
                                     help="Received signal strength indicator")
            frequency   = st.slider("🔄 Frequency (MHz)",        2420.0,2480.0,2450.0, 0.5,
                                     help="Microwave sensor operating frequency")
            temperature = st.slider("🌡️ Temperature (°C)",         5.0, 45.0, 25.0, 0.5,
                                     help="Ambient temperature during measurement")

            submitted = st.form_submit_button("🔬 Analyze Seed Quality", use_container_width=True)

        # Live moisture indicator below the form
        if moisture < 7:
            mc, mt = "#FFAA00", "⚠️ Under-dried"
        elif moisture <= 13.9:
            mc, mt = "#00CC88", "✅ Optimal"
        elif moisture <= 17:
            mc, mt = "#FFAA00", "⚠️ Borderline"
        else:
            mc, mt = "#FF4444", "❌ High Risk"

        st.markdown(f"""
        <div style="background:#161B22;border:1px solid #30363D;border-radius:10px;
                    padding:0.75rem 1rem;margin-top:0.5rem;display:flex;justify-content:space-between;align-items:center;">
          <span style="color:#8B949E;font-size:0.85rem;">Moisture Preview</span>
          <span style="color:{mc};font-weight:600;">{moisture:.1f}% — {mt}</span>
        </div>
        """, unsafe_allow_html=True)

    with col_result:
        if submitted:
            if not api_ok:
                st.error("API is not running. Start `python api.py` first.")
            else:
                payload = {
                    "attenuation_db":  attenuation,
                    "signal_strength": signal,
                    "frequency_mhz":   frequency,
                    "temperature_c":   temperature,
                    "moisture_percent": moisture,
                }
                with st.spinner("Analyzing…"):
                    result, err = call_api(payload)

                if err:
                    st.error(err)
                elif result:
                    result["sensor_input"] = payload
                    result["timestamp"] = pd.Timestamp.now().strftime("%H:%M:%S")
                    st.session_state.history.append(result)
                    st.session_state.last_result = result

                    label = result["quality_label"]
                    score = result["quality_score"]
                    badge_cls = f"badge-{label.lower()}"

                    st.markdown(f"""
                    <div style="text-align:center;margin-bottom:0.75rem;">
                      <span class="quality-badge {badge_cls}">{label.upper()}</span>
                    </div>
                    """, unsafe_allow_html=True)

                    r1, r2 = st.columns(2)
                    with r1:
                        st.plotly_chart(make_gauge(score, label), use_container_width=True, key="man_gauge")
                    with r2:
                        st.plotly_chart(make_moisture_gauge(result["moisture_percent"]), use_container_width=True, key="man_moist")

                    st.plotly_chart(make_probability_chart(result["probabilities"]), use_container_width=True, key="man_prob")

                    box_class = "info-box" if label == "Good" else "warn-box" if label == "Borderline" else "error-box"
                    st.markdown(f'<div class="{box_class}">💬 {result["recommendation"]}</div>', unsafe_allow_html=True)

                    # Score breakdown
                    with st.expander("📊 Score Breakdown"):
                        st.markdown(f"""
                        | Component | Value | Weight |
                        |-----------|-------|--------|
                        | Moisture-based | {moisture:.1f}% → see chart | 70% |
                        | ML Confidence  | {result['confidence']*100:.1f}% | 30% |
                        | **Final Score** | **{score}/100** | — |
                        """)
        else:
            st.markdown("""
            <div style="background:#161B22;border:1px dashed #30363D;border-radius:12px;
                        padding:3rem;text-align:center;color:#8B949E;margin-top:1rem;">
              <div style="font-size:2.5rem;margin-bottom:0.75rem;">⚙️</div>
              <div>Adjust sliders and click <strong style="color:#58A6FF;">"Analyze Seed Quality"</strong></div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  MODE 3: BATCH ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif mode == "📊 Batch Analysis":
    st.markdown('<div class="section-header">📊 Batch Analysis — Moisture vs Quality</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
    Generate multiple simulated readings to analyze moisture distribution and quality trends across your seed batch.
    </div>
    """, unsafe_allow_html=True)

    col_ctrl, col_chart = st.columns([1, 2])

    with col_ctrl:
        n = st.slider("Number of simulated readings", 10, 200, 50)
        seed_val = st.number_input("Random seed (for reproducibility)", 0, 9999, 42)

        if st.button("🚀 Run Batch Analysis"):
            if not api_ok:
                st.error("API is not running.")
            else:
                random.seed(seed_val)
                np.random.seed(seed_val)
                results = []
                prog = st.progress(0, "Running batch…")
                for i in range(n):
                    inp = simulate_bluetooth_reading()
                    res, err = call_api(inp)
                    if res:
                        results.append({**inp, **res})
                    prog.progress((i+1)/n)
                prog.empty()

                st.session_state["batch_results"] = results
                st.success(f"✅ {len(results)} readings analyzed")

    with col_chart:
        if "batch_results" in st.session_state and st.session_state["batch_results"]:
            df_b = pd.DataFrame(st.session_state["batch_results"])
            color_map = {"Good": "#00CC88", "Borderline": "#FFAA00", "Poor": "#FF4444"}
            df_b["color"] = df_b["quality_label"].map(color_map)

            fig_scatter = px.scatter(
                df_b, x="moisture_percent", y="quality_score",
                color="quality_label",
                color_discrete_map=color_map,
                title="Moisture (%) vs Quality Score",
                labels={"moisture_percent": "Moisture (%)", "quality_score": "Quality Score (0–100)"},
                template="plotly_dark",
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,17,23,0.8)",
                height=320,
                margin=dict(t=40, b=30, l=40, r=20),
            )
            # Add threshold vlines
            for x, c, lbl in [(7, "#2ECC71","7% min"), (14, "#FFAA00","14% border"), (17, "#FF4444","17% poor")]:
                fig_scatter.add_vline(x=x, line_dash="dash", line_color=c,
                                       annotation_text=lbl, annotation_font_color=c)
            st.plotly_chart(fig_scatter, use_container_width=True)

        else:
            st.markdown("""
            <div style="background:#161B22;border:1px dashed #30363D;border-radius:12px;
                        padding:3rem;text-align:center;color:#8B949E;">
              <div style="font-size:2rem;margin-bottom:0.5rem;">📊</div>
              Set parameters and click <strong style="color:#58A6FF;">Run Batch Analysis</strong>
            </div>
            """, unsafe_allow_html=True)

    # Results table + summary
    if "batch_results" in st.session_state and st.session_state["batch_results"]:
        df_b = pd.DataFrame(st.session_state["batch_results"])

        tab1, tab2, tab3 = st.tabs(["📋 Data Table", "📈 Distribution", "📉 Correlation"])

        with tab1:
            display_df = df_b[["moisture_percent","quality_label","quality_score","confidence","moisture_category"]].copy()
            display_df.columns = ["Moisture (%)", "Quality", "Score", "Confidence", "Category"]
            display_df["Score"]      = display_df["Score"].round(1)
            display_df["Confidence"] = (display_df["Confidence"]*100).round(1).astype(str) + "%"
            st.dataframe(display_df, use_container_width=True, hide_index=True, height=300)

        with tab2:
            fig_hist = px.histogram(
                df_b, x="moisture_percent", color="quality_label",
                color_discrete_map={"Good":"#00CC88","Borderline":"#FFAA00","Poor":"#FF4444"},
                nbins=30, barmode="overlay", opacity=0.75,
                title="Moisture Distribution by Quality",
                template="plotly_dark",
                labels={"moisture_percent": "Moisture (%)"}
            )
            fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)", height=300)
            st.plotly_chart(fig_hist, use_container_width=True)

        with tab3:
            fig_corr = px.scatter(
                df_b, x="attenuation_db", y="moisture_percent",
                color="quality_label",
                color_discrete_map={"Good":"#00CC88","Borderline":"#FFAA00","Poor":"#FF4444"},
                title="Attenuation (dB) vs Moisture (%) Correlation",
                template="plotly_dark",
                trendline="ols",
            )
            fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,17,23,0.8)", height=300)
            st.plotly_chart(fig_corr, use_container_width=True)

        # Summary cards
        st.markdown('<div class="section-header">📌 Batch Summary</div>', unsafe_allow_html=True)
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        vc = df_b["quality_label"].value_counts()
        sc1.metric("Total Samples",  len(df_b))
        sc2.metric("✅ Good",         vc.get("Good", 0))
        sc3.metric("⚠️ Borderline",  vc.get("Borderline", 0))
        sc4.metric("❌ Poor",         vc.get("Poor", 0))
        sc5.metric("Avg Score",       f"{df_b['quality_score'].mean():.1f}/100")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#8B949E;font-size:0.8rem;padding:0.5rem 0;">
  🌾 <strong style="color:#58A6FF;">SeedGuard AI</strong> &nbsp;|&nbsp;
  Research refs: GRDC · Stored Grain Australia · MSU Extension &nbsp;|&nbsp;
  Optimal Wheat Moisture: <strong style="color:#00CC88;">7–13.9%</strong>
</div>
""", unsafe_allow_html=True)
