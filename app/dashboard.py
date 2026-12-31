import os
import sys
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from tensorflow.keras.models import load_model
from environment.digital_twin import DigitalTwin
from models.dqn_agent import DQNAgent
from utils.preprocessing2 import SEQUENCE_LENGTH, FEATURE_COLUMNS


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Pipeline Monitoring System",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 AI Pipeline Monitoring System")
st.caption("Digital Twin • LSTM Leak Severity Prediction • Isolation Forest • DQN")

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07);
    padding: 12px 14px;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.16);
}
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(128,128,128,0.18);
}
.status-panel {
    padding: 15px 18px;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.25);
    margin: 8px 0 16px 0;
}
.small-muted {
    font-size: 0.85rem;
    opacity: 0.75;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. MODEL PATHS AND VALIDATION
# ============================================================

MODEL_DIR = os.path.join(BASE_DIR, "models_saved")

MODEL_PATH = os.path.join(MODEL_DIR, "lstm_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
DQN_MODEL_PATH = os.path.join(MODEL_DIR, "dqn_model.pth")
ANOMALY_MODEL_PATH = os.path.join(MODEL_DIR, "anomaly_model.pkl")

REQUIRED_FILES = [
    MODEL_PATH,
    SCALER_PATH,
    DQN_MODEL_PATH,
    ANOMALY_MODEL_PATH,
]

missing_files = [
    path for path in REQUIRED_FILES
    if not os.path.exists(path)
]

if missing_files:
    st.error("The following required model files are missing:")
    for path in missing_files:
        st.code(path)
    st.stop()


# ============================================================
# 4. LOAD TRAINED MODELS ONCE
# ============================================================

@st.cache_resource
def load_ai_models():

    lstm_model = load_model(
        MODEL_PATH,
        compile=False
    )

    scaler = joblib.load(SCALER_PATH)

    agent = DQNAgent(
        state_size=4,
        action_size=5
    )

    state_dict = torch.load(
        DQN_MODEL_PATH,
        map_location="cpu"
    )

    agent.model.load_state_dict(state_dict)
    agent.model.eval()
    agent.epsilon = 0.0

    anomaly_detectors = joblib.load(
        ANOMALY_MODEL_PATH
    )

    if not isinstance(anomaly_detectors, dict):
        raise TypeError(
            "Expected anomaly_model.pkl to contain section-wise detectors."
        )

    required_sections = {"A", "B", "C"}

    if not required_sections.issubset(anomaly_detectors.keys()):
        raise ValueError(
            "The anomaly model dictionary must contain Sections A, B and C."
        )

    return (
        lstm_model,
        scaler,
        agent,
        anomaly_detectors
    )


try:

    model, scaler, trained_agent, anomaly_detectors = (
        load_ai_models()
    )

except Exception as error:

    st.error(
        f"Unable to load the trained AI models: {error}"
    )

    st.stop()


# ============================================================
# 5. FEATURE VALIDATION
# ============================================================

SECTION_NAMES = ["A", "B", "C"]

# Number of consecutive readings required to open or resolve an alert.
ALERT_CONFIRMATION_COUNT = 3

ANOMALY_FEATURE_COLUMNS = [
    "pressure",
    "flow",
    "temperature"
]

if len(FEATURE_COLUMNS) != 3:

    st.error(
        "The current dashboard expects three LSTM features: "
        "pressure, flow and temperature."
    )

    st.stop()


# ============================================================
# 6. SESSION-STATE INITIALIZATION
# ============================================================

def create_section_history():

    return {
        name: {
            "Pressure": [],
            "Flow": [],
            "Temperature": [],
        }
        for name in SECTION_NAMES
    }


def initialize_simulation():

    """Create a fresh Digital Twin and clear all monitoring history."""

    twin = DigitalTwin()
    twin.create_leak()

    st.session_state.twin = twin
    st.session_state.simulation_running = False
    st.session_state.iteration = 0

    st.session_state.last_state = None
    st.session_state.last_analysis = None

    st.session_state.section_history = (
        create_section_history()
    )

    st.session_state.pressure_data = []
    st.session_state.flow_data = []
    st.session_state.temperature_data = []

    st.session_state.anomaly_stats = {

        name: {
            "total_checks": 0,
            "anomalies": 0,
            "history": [],
        }

        for name in SECTION_NAMES
    }

    st.session_state.anomaly_events = []
    st.session_state.total_event_count = 0

    st.session_state.previous_anomaly_state = {
        name: False for name in SECTION_NAMES
    }

    st.session_state.active_alerts = {}

    # Consecutive-reading counters for alert stability
    st.session_state.alert_streaks = {
        name: {
            "anomaly": 0,
            "normal": 0
        }
        for name in SECTION_NAMES
    }

    # Cumulative confusion-matrix counts for simulation-only evaluation.
    st.session_state.evaluation = {
        name: {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for name in SECTION_NAMES
    }

    st.session_state.previous_monitor_section = None

    st.session_state.localization_checks = 0
    st.session_state.localization_correct = 0

    st.session_state.leak_detection_checks = 0
    st.session_state.leak_detection_correct = 0


if "twin" not in st.session_state:

    initialize_simulation()


# ============================================================
# 7. SIMULATION CONTROLS
# ============================================================

st.subheader("Simulation Controls")

control_col1, control_col2, control_col3, control_col4 = (
    st.columns([1, 1, 1, 2])
)

with control_col1:

    if st.button(
        "▶ Start",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.simulation_running,
    ):

        st.session_state.simulation_running = True
        st.rerun()


with control_col2:

    if st.button(
        "⏸ Pause",
        use_container_width=True,
        disabled=not st.session_state.simulation_running,
    ):

        st.session_state.simulation_running = False
        st.rerun()


with control_col3:

    if st.button(
        "↻ Reset",
        use_container_width=True,
    ):

        initialize_simulation()
        st.rerun()


with control_col4:

    if st.session_state.simulation_running:

        st.success(
            "Simulation running • Refresh interval: 2 seconds"
        )

    else:

        st.info(
            "Simulation paused • Click Start to begin"
        )


st.caption(
    "The Digital Twin advances one simulation step every 2 seconds "
    "while the simulation is running. Pausing preserves the current readings."
)

st.divider()


# ============================================================
# 8. PROCESS ONE SIMULATION STEP
# ============================================================

def process_simulation_step():

    """Advance the Digital Twin once and run the monitoring pipeline."""

    twin = st.session_state.twin

    state = twin.update()

    st.session_state.iteration += 1

    iteration = st.session_state.iteration

    current_anomaly_sections = []

    section_anomaly_scores = {}

    section_sensor_values = {}

    # --------------------------------------------------------
    # 8A. SECTION-WISE ANOMALY DETECTION
    # --------------------------------------------------------

    for name in SECTION_NAMES:

        sensor = state[name]

        pressure_value = float(sensor["pressure"])
        flow_value = float(sensor["flow"])
        temperature_value = float(sensor["temperature"])

        section_sensor_values[name] = {

            "pressure": pressure_value,
            "flow": flow_value,
            "temperature": temperature_value,

        }

        sensor_input = pd.DataFrame(

            [[
                pressure_value,
                flow_value,
                temperature_value
            ]],

            columns=ANOMALY_FEATURE_COLUMNS

        )

        detector = anomaly_detectors[name]

        prediction = int(
            detector.predict(sensor_input)[0]
        )

        score = float(
            np.asarray(
                detector.anomaly_score(sensor_input)
            ).reshape(-1)[0]
        )

        is_anomaly = prediction == -1

        section_anomaly_scores[name] = score

        stats = st.session_state.anomaly_stats[name]

        stats["total_checks"] += 1

        if is_anomaly:

            stats["anomalies"] += 1

            current_anomaly_sections.append(name)

        # ----------------------------------------------------
        # SIMULATION-ONLY CLASSIFICATION METRICS
        # ----------------------------------------------------

        actual_section = getattr(
            twin,
            "leak_section",
            None
        )

        ground_truth_positive = (
            actual_section == name
        )

        confusion = st.session_state.evaluation[name]

        if ground_truth_positive and is_anomaly:

            confusion["TP"] += 1

        elif not ground_truth_positive and is_anomaly:

            confusion["FP"] += 1

        elif ground_truth_positive and not is_anomaly:

            confusion["FN"] += 1

        else:

            confusion["TN"] += 1

        # ----------------------------------------------------
        # ALERT LIFECYCLE
        # OPEN ALERT / RESOLVE ALERT
        # ----------------------------------------------------

        # ----------------------------------------------------
        # ALERT STABILITY: 3 CONSECUTIVE READINGS
        # ----------------------------------------------------

        streak = st.session_state.alert_streaks[name]

        was_active = name in st.session_state.active_alerts

        now_timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        # Update consecutive-reading counters
        if is_anomaly:
            streak["anomaly"] += 1
            streak["normal"] = 0
        else:
            streak["normal"] += 1
            streak["anomaly"] = 0

        # ----------------------------------------------------
        # OPEN ALERT AFTER 3 CONSECUTIVE ANOMALIES
        # ----------------------------------------------------

        if not was_active and streak["anomaly"] >= ALERT_CONFIRMATION_COUNT:

            event = {
                "Timestamp": now_timestamp,
                "Iteration": iteration,
                "Section": name,
                "Event": "ALERT OPENED",
                "Status": "ACTIVE",
                "Pressure (bar)": round(pressure_value, 2),
                "Flow (m3/h)": round(flow_value, 2),
                "Temperature (C)": round(temperature_value, 2),
                "Anomaly Score": round(score, 4),
            }

            st.session_state.active_alerts[name] = event.copy()

            st.session_state.anomaly_events.append(event)

            st.session_state.total_event_count += 1

        # ----------------------------------------------------
        # RESOLVE ALERT AFTER 3 CONSECUTIVE NORMAL READINGS
        # ----------------------------------------------------

        elif was_active and streak["normal"] >= ALERT_CONFIRMATION_COUNT:

            event = {
                "Timestamp": now_timestamp,
                "Iteration": iteration,
                "Section": name,
                "Event": "ALERT RESOLVED",
                "Status": "RESOLVED",
                "Pressure (bar)": round(pressure_value, 2),
                "Flow (m3/h)": round(flow_value, 2),
                "Temperature (C)": round(temperature_value, 2),
                "Anomaly Score": round(score, 4),
            }

            st.session_state.active_alerts.pop(name, None)

            st.session_state.anomaly_events.append(event)

            st.session_state.total_event_count += 1

            streak["normal"] = 0

        # ----------------------------------------------------
        # UPDATE EXISTING ACTIVE ALERT
        # ----------------------------------------------------

        elif was_active and is_anomaly:

            st.session_state.active_alerts[name].update({

                "Timestamp": now_timestamp,
                "Iteration": iteration,

                "Pressure (bar)": round(pressure_value, 2),
                "Flow (m3/h)": round(flow_value, 2),
                "Temperature (C)": round(temperature_value, 2),

                "Anomaly Score": round(score, 4),

            })

        # Keep event history limited
        st.session_state.anomaly_events = (
            st.session_state.anomaly_events[-1000:]
        )

        

        # ----------------------------------------------------
        # STORE ANOMALY HISTORY
        # ----------------------------------------------------

        stats["history"].append({

            "iteration": iteration,
            "score": score,
            "is_anomaly": int(is_anomaly),

        })

        stats["history"] = (
            stats["history"][-200:]
        )

        # ----------------------------------------------------
        # STORE SENSOR HISTORY
        # ----------------------------------------------------

        history = st.session_state.section_history[name]

        history["Pressure"].append(
            pressure_value
        )

        history["Flow"].append(
            flow_value
        )

        history["Temperature"].append(
            temperature_value
        )

        for key in history:

            history[key] = history[key][-50:]


    # --------------------------------------------------------
    # 8B. SELECT THE SECTION TO MONITOR
    # --------------------------------------------------------

    if current_anomaly_sections:

        monitor_section = min(

            current_anomaly_sections,

            key=lambda section: (
                section_anomaly_scores[section]
            )

        )

    else:

        monitor_section = (
            st.session_state.previous_monitor_section or "A"
        )


    if monitor_section != st.session_state.previous_monitor_section:

        st.session_state.pressure_data = []
        st.session_state.flow_data = []
        st.session_state.temperature_data = []

        st.session_state.previous_monitor_section = (
            monitor_section
        )


    pressure = section_sensor_values[monitor_section]["pressure"]

    flow = section_sensor_values[monitor_section]["flow"]

    temperature = section_sensor_values[monitor_section]["temperature"]

    st.session_state.pressure_data.append(pressure)
    st.session_state.flow_data.append(flow)
    st.session_state.temperature_data.append(temperature)

    st.session_state.pressure_data = (
        st.session_state.pressure_data[-100:]
    )

    st.session_state.flow_data = (
        st.session_state.flow_data[-100:]
    )

    st.session_state.temperature_data = (
        st.session_state.temperature_data[-100:]
    )


    # --------------------------------------------------------
    # 8C. LSTM LEAK SEVERITY PREDICTION
    # --------------------------------------------------------

    severity = 0.0

    prediction_ready = (
        len(st.session_state.pressure_data)
        >= SEQUENCE_LENGTH
    )

    if prediction_ready:

        sequence_df = pd.DataFrame({

            "pressure": (
                st.session_state.pressure_data[-SEQUENCE_LENGTH:]
            ),

            "flow": (
                st.session_state.flow_data[-SEQUENCE_LENGTH:]
            ),

            "temperature": (
                st.session_state.temperature_data[-SEQUENCE_LENGTH:]
            ),

        })

        sequence_df = sequence_df[FEATURE_COLUMNS]

        scaled_sequence = scaler.transform(
            sequence_df
        )

        sequence = scaled_sequence.reshape(

            1,
            SEQUENCE_LENGTH,
            len(FEATURE_COLUMNS)

        )

        prediction = model.predict(
            sequence,
            verbose=0
        )

        severity = float(
            np.clip(float(prediction[0][0]), 0.0, 1.0)
        )

    severity_percent = severity * 100.0

    if severity_percent < 30:

        health = "Healthy"

    elif severity_percent < 70:

        health = "Warning"

    else:

        health = "Critical"


    # --------------------------------------------------------
    # 8D. SIMULATION-ONLY VALIDATION
    # --------------------------------------------------------

    actual_leak_section = getattr(
        twin,
        "leak_section",
        None
    )

    if actual_leak_section in SECTION_NAMES:

        st.session_state.localization_checks += 1

        st.session_state.leak_detection_checks += 1

        if current_anomaly_sections == [actual_leak_section]:

            st.session_state.localization_correct += 1

        if actual_leak_section in current_anomaly_sections:

            st.session_state.leak_detection_correct += 1

    localization_checks = (
        st.session_state.localization_checks
    )

    localization_accuracy = (

        st.session_state.localization_correct
        / localization_checks * 100

        if localization_checks else 0.0

    )

    detection_checks = (
        st.session_state.leak_detection_checks
    )

    detection_recall = (

        st.session_state.leak_detection_correct
        / detection_checks * 100

        if detection_checks else 0.0

    )

    total_checks = sum(

        st.session_state.anomaly_stats[name]["total_checks"]

        for name in SECTION_NAMES

    )

    total_anomalies = sum(

        st.session_state.anomaly_stats[name]["anomalies"]

        for name in SECTION_NAMES

    )

    overall_anomaly_rate = (

        total_anomalies / total_checks * 100

        if total_checks else 0.0

    )


    # --------------------------------------------------------
    # 8E. CLASSIFICATION METRICS
    # --------------------------------------------------------

    totals = {

        key: sum(
            st.session_state.evaluation[name][key]
            for name in SECTION_NAMES
        )

        for key in ("TP", "FP", "FN", "TN")

    }

    tp = totals["TP"]
    fp = totals["FP"]
    fn = totals["FN"]

    precision = (
        tp / (tp + fp)
        if (tp + fp) else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) else 0.0
    )

    f1_score = (

        2 * precision * recall / (precision + recall)

        if (precision + recall) else 0.0

    )


    # --------------------------------------------------------
    # 8F. STORE RESULTS FOR DISPLAY
    # --------------------------------------------------------

    st.session_state.last_state = state

    st.session_state.last_analysis = {

        "iteration": iteration,

        "monitor_section": monitor_section,

        "pressure": pressure,
        "flow": flow,
        "temperature": temperature,

        "severity": severity,
        "severity_percent": severity_percent,

        "prediction_ready": prediction_ready,

        "health": health,

        "current_anomaly_sections": current_anomaly_sections,

        "section_anomaly_scores": section_anomaly_scores,

        "section_sensor_values": section_sensor_values,

        "localization_accuracy": localization_accuracy,

        "detection_recall": detection_recall,

        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,

        "confusion_totals": totals,

        "overall_anomaly_rate": overall_anomaly_rate,

        "actual_leak_section": actual_leak_section,

    }

# ============================================================
# 9. DASHBOARD RECOMMENDATION LOGIC
# ============================================================

def build_monitoring_recommendation(analysis):

    """Return monitoring guidance; this is not a DQN action."""

    anomalous = analysis["current_anomaly_sections"]

    severity = analysis["severity_percent"]

    ready = analysis["prediction_ready"]

    if len(anomalous) > 1:

        return (

            "Multiple sections require inspection",

            "warning",

            "Review the flagged sections and compare their latest sensor "
            "readings. Do not assume a single leak location while multiple "
            "sections are anomalous."

        )

    if len(anomalous) == 1:

        section = anomalous[0]

        return (

            f"Inspect Section {section}",

            "warning",

            f"Section {section} is currently flagged by Isolation Forest. "
            "Verify its pressure, flow and temperature trends before taking "
            "operational action."

        )

    if ready and severity >= 70:

        return (

            "Review critical severity estimate",

            "error",

            "The LSTM severity estimate is in the Critical band, although "
            "no section is currently flagged. Review recent sensor trends "
            "and validate the reading."

        )

    if ready and severity >= 30:

        return (

            "Continue close monitoring",

            "warning",

            "The LSTM severity estimate is in the Warning band. Continue "
            "monitoring sensor trends and check for emerging anomalies."

        )

    if not ready:

        return (

            "Collecting sensor history",

            "info",

            "Wait until the LSTM sequence is complete. Anomaly detection "
            "is active meanwhile."

        )

    return (

        "Continue normal monitoring",

        "success",

        "No current section anomaly is flagged and the LSTM severity "
        "estimate is below the Warning band."

    )


# ============================================================
# 10. RENDER THE DASHBOARD
# ============================================================

def render_dashboard():

    """Render the latest stored simulation results."""

    analysis = st.session_state.last_analysis

    state = st.session_state.last_state

    if analysis is None or state is None:

        st.info(
            "The simulation has not started yet. Click **Start** "
            "to begin generating Digital Twin sensor readings."
        )

        return

    iteration = analysis["iteration"]

    monitor_section = analysis["monitor_section"]

    severity_percent = analysis["severity_percent"]

    health = analysis["health"]

    current_anomaly_sections = (
        analysis["current_anomaly_sections"]
    )

    section_anomaly_scores = (
        analysis["section_anomaly_scores"]
    )

    section_sensor_values = (
        analysis["section_sensor_values"]
    )

    st.caption(
        f"Monitoring iteration: {iteration}  |  "
        f"AI-selected section: {monitor_section}"
    )


    # ----------------------------------------------------
    # SYSTEM STATUS BASED ON CONFIRMED ACTIVE ALERTS
    # ----------------------------------------------------

    active_sections = sorted(
        st.session_state.active_alerts.keys()
    )

    if len(active_sections) > 1:

        st.error(
            "SYSTEM ALERT · Confirmed anomalies in Sections: "
            + ", ".join(active_sections)
        )

    elif len(active_sections) == 1:

        st.error(
            f"SYSTEM ALERT · Confirmed anomaly in Section {active_sections[0]}"
        )

    elif len(current_anomaly_sections) > 0:

        st.warning(
            "POTENTIAL ANOMALY · Waiting for consecutive-reading confirmation"
        )

    elif health == "Critical":

        st.error(
            "SYSTEM STATUS · Critical LSTM severity estimate"
        )

    elif health == "Warning":

        st.warning(
            "SYSTEM STATUS · Warning severity band"
        )

    else:

        st.success(
            "SYSTEM STATUS · No confirmed active alerts"
        )

    # --------------------------------------------------------
    # 10A. MAIN SENSOR KPIs
    # --------------------------------------------------------

    st.subheader("📊 Live Sensor KPI Cards")

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

    kpi1.metric(
        "Pressure",
        f"{analysis['pressure']:.2f} bar"
    )

    kpi2.metric(
        "Flow Rate",
        f"{analysis['flow']:.2f} m³/h"
    )

    kpi3.metric(
        "Temperature",
        f"{analysis['temperature']:.2f} °C"
    )

    if analysis["prediction_ready"]:

        kpi4.metric(
            "Predicted Leak Severity",
            f"{severity_percent:.2f}%"
        )

    else:

        kpi4.metric(
            "Predicted Leak Severity",
            "Collecting data"
        )

    kpi5.metric(
        "Pipeline Health",
        health
    )

    st.divider()


    # --------------------------------------------------------
    # 10B. SECTION MONITORING
    # --------------------------------------------------------

    st.subheader("🏭 Pipeline Section Monitoring")

    section_columns = st.columns(3)

    for index, name in enumerate(SECTION_NAMES):

        values = section_sensor_values[name]

        history = st.session_state.section_history[name]

        stats = st.session_state.anomaly_stats[name]

        with section_columns[index]:

            st.markdown(f"#### Section {name}")

            if name in current_anomaly_sections:

                st.error("🚨 Anomaly detected")

            else:

                st.success("✓ Normal sensor behavior")


            # Digital Twin ground truth is labelled separately
            # from the AI anomaly result.

            if analysis["actual_leak_section"] == name:

                st.warning(
                    "Digital Twin: leak injected"
                )

            else:

                st.caption(
                    "Digital Twin: no leak injected here"
                )


            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Pressure",
                f"{values['pressure']:.1f}"
            )

            m2.metric(
                "Flow",
                f"{values['flow']:.1f}"
            )

            m3.metric(
                "Temp.",
                f"{values['temperature']:.1f}"
            )


            anomaly_rate = (

                stats["anomalies"]
                / stats["total_checks"] * 100

                if stats["total_checks"] else 0.0

            )

            st.caption(
                f"Anomaly score: {section_anomaly_scores[name]:.4f}  |  "
                f"Anomaly rate: {anomaly_rate:.1f}%"
            )

            section_df = pd.DataFrame(history)

            if not section_df.empty:

                st.line_chart(

                    section_df[
                        ["Pressure", "Flow", "Temperature"]
                    ],

                    height=190

                )

    st.divider()


    # --------------------------------------------------------
    # 10C. OVERALL ANOMALY DETECTION
    # --------------------------------------------------------

    st.subheader("🚨 AI-Based Anomaly Detection")

    active_alerts = st.session_state.active_alerts

    active_sections = sorted(
        active_alerts.keys()
    )

    alert_col1, alert_col2 = st.columns([2, 1])

    with alert_col1:

        if active_sections:

            st.error(
                "ACTIVE ALERTS · "
                + ", ".join(
                    f"Section {name}"
                    for name in active_sections
                )
            )

        else:

            st.success(
                "NO ACTIVE ALERTS · All sections are currently "
                "below the anomaly decision boundary."
            )

    with alert_col2:

        st.metric(
            "Active alert count",
            len(active_sections)
        )


    if active_sections:

        active_rows = []

        for section_name in active_sections:

            active_rows.append(
                active_alerts[section_name]
            )

        st.markdown("**Current active alerts**")

        st.dataframe(
            pd.DataFrame(active_rows),
            use_container_width=True,
            hide_index=True
        )


    # --------------------------------------------------------
    # SECTION ANOMALY COUNTS
    # --------------------------------------------------------

    anomaly_columns = st.columns(3)

    for index, name in enumerate(SECTION_NAMES):

        stats = st.session_state.anomaly_stats[name]

        anomaly_rate = (

            stats["anomalies"]
            / stats["total_checks"] * 100

            if stats["total_checks"] else 0.0

        )

        with anomaly_columns[index]:

            st.metric(

                f"Section {name} anomaly count",

                f"{stats['anomalies']} / {stats['total_checks']}"

            )

            st.metric(
                "Cumulative anomaly rate",
                f"{anomaly_rate:.2f}%"
            )


    st.metric(
        "Overall anomaly rate",
        f"{analysis['overall_anomaly_rate']:.2f}%"
    )


    # --------------------------------------------------------
    # CLASSIFICATION METRICS
    # --------------------------------------------------------

    st.markdown(
        "#### Detection evaluation (Digital Twin simulation)"
    )

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Precision",
        f"{analysis['precision'] * 100:.2f}%"
    )

    metric_cols[1].metric(
        "Recall",
        f"{analysis['recall'] * 100:.2f}%"
    )

    metric_cols[2].metric(
        "F1-score",
        f"{analysis['f1_score'] * 100:.2f}%"
    )

    totals = analysis["confusion_totals"]

    st.caption(
        f"TP: {totals['TP']} · FP: {totals['FP']} · "
        f"FN: {totals['FN']} · TN: {totals['TN']}"
    )

    st.caption(
        "Metrics treat the Digital Twin's injected section as the "
        "positive class at each simulation step. They are simulation "
        "metrics, not field performance."
    )


    # --------------------------------------------------------
    # ANOMALY SCORE TREND CHART
    # --------------------------------------------------------

    anomaly_fig, anomaly_ax = plt.subplots(
        figsize=(12, 3.8)
    )

    for name in SECTION_NAMES:

        history_df = pd.DataFrame(
            st.session_state.anomaly_stats[name]["history"]
        )

        if not history_df.empty:

            anomaly_ax.plot(

                history_df["iteration"],

                history_df["score"],

                label=f"Section {name}",

            )

    anomaly_ax.axhline(

        y=0,

        linestyle="--",

        linewidth=1,

        label="Decision boundary",

    )

    anomaly_ax.set_title(
        "Isolation Forest Anomaly Score Trends"
    )

    anomaly_ax.set_xlabel(
        "Monitoring iteration"
    )

    anomaly_ax.set_ylabel(
        "Anomaly score"
    )

    anomaly_ax.grid(alpha=0.3)

    anomaly_ax.legend(loc="best")

    st.pyplot(
        anomaly_fig,
        use_container_width=True
    )

    plt.close(anomaly_fig)

    st.divider()


    # --------------------------------------------------------
    # 10D. AI LEAK LOCALIZATION
    # --------------------------------------------------------

    st.subheader("📍 AI Leak Localization")

    if len(current_anomaly_sections) == 1:

        st.warning(
            f"Suspected leak location: Pipeline Section "
            f"{current_anomaly_sections[0]}"
        )

    elif len(current_anomaly_sections) > 1:

        st.warning(
            "Multiple anomalous sections: "
            + ", ".join(current_anomaly_sections)
        )

    else:

        st.success(
            "No leak-related anomaly detected in this step."
        )


    loc_col1, loc_col2 = st.columns(2)

    loc_col1.metric(
        "Exact localization accuracy",
        f"{analysis['localization_accuracy']:.2f}%"
    )

    loc_col2.metric(
        "Leak detection recall",
        f"{analysis['detection_recall']:.2f}%"
    )

    st.caption(
        "These validation metrics use the Digital Twin's known injected "
        "leak section as simulation ground truth. They are not real-world "
        "field accuracy measurements."
    )

    st.divider()

    # --------------------------------------------------------
    # 10E. SENSOR TREND CHART
    # --------------------------------------------------------

    st.subheader("📈 Sensor Trends")

    trend_df = pd.DataFrame({

        "Pressure": st.session_state.pressure_data,

        "Flow": st.session_state.flow_data,

        "Temperature": st.session_state.temperature_data,

    })

    if not trend_df.empty:

        st.line_chart(
            trend_df,
            height=320
        )

    st.caption(
        f"Trend chart is displaying Section {monitor_section}."
    )

    st.divider()


    # --------------------------------------------------------
    # 10F. LSTM PREDICTION AND DQN DECISION
    # --------------------------------------------------------

    st.subheader(
        "🤖 AI Prediction and Reinforcement Learning"
    )

    ai_col1, ai_col2 = st.columns(2)

    with ai_col1:

        st.markdown(
            "#### LSTM Leak Severity Prediction"
        )

        if analysis["prediction_ready"]:

            st.metric(
                "Predicted severity",
                f"{severity_percent:.2f}%"
            )

            st.progress(

                min(
                    max(analysis["severity"], 0.0),
                    1.0
                ),

                text=f"Severity: {severity_percent:.2f}%"

            )

        else:

            remaining = max(

                SEQUENCE_LENGTH
                - len(st.session_state.pressure_data),

                0

            )

            st.info(
                f"Collecting sensor history. "
                f"{remaining} more readings are needed before prediction."
            )

        st.caption(
            "The LSTM output is displayed as predicted leak severity, "
            "not leak probability."
        )


    with ai_col2:

        st.markdown(
            "#### DQN Recommended Action"
        )

        st.warning(
            "DQN recommendation is withheld because the trained agent "
            "expects four inputs in this order: pressure, flow, "
            "leak probability, leak severity."
        )

        st.caption(
            "The current dashboard has an LSTM severity estimate but does "
            "not have a verified sensor-derived leak-probability estimate. "
            "Passing severity twice would give the DQN an incorrect state. "
            "The trained DQN model is loaded, but no unverified action is shown."
        )


    # --------------------------------------------------------
    # MONITORING RECOMMENDATION
    # --------------------------------------------------------

    st.markdown(
        "#### Monitoring recommendation"
    )

    (
        recommendation,
        recommendation_level,
        recommendation_detail
    ) = build_monitoring_recommendation(analysis)

    if recommendation_level == "error":

        st.error(
            f"**{recommendation}**\n\n{recommendation_detail}"
        )

    elif recommendation_level == "warning":

        st.warning(
            f"**{recommendation}**\n\n{recommendation_detail}"
        )

    elif recommendation_level == "success":

        st.success(
            f"**{recommendation}**\n\n{recommendation_detail}"
        )

    else:

        st.info(
            f"**{recommendation}**\n\n{recommendation_detail}"
        )

    st.caption(
        "These are transparent monitoring suggestions, not automated "
        "valve or shutdown commands and not DQN output."
    )

    st.divider()


    # --------------------------------------------------------
    # 10G. ANOMALY EVENT LOG
    # --------------------------------------------------------

    st.subheader("📋 Anomaly Event Log")

    event_col1, event_col2, event_col3 = st.columns(3)

    events = st.session_state.anomaly_events

    active_alerts = st.session_state.active_alerts

    event_col1.metric(
        "Alert lifecycle events",
        st.session_state.total_event_count
    )

    event_col2.metric(
        "Currently active",
        len(active_alerts)
    )

    latest_open = next(

        (
            event
            for event in reversed(events)
            if event["Event"] == "ALERT OPENED"
        ),

        None

    )

    if latest_open:

        event_col3.metric(

            "Most recently opened",

            f"Section {latest_open['Section']}",

            delta=latest_open["Timestamp"]

        )

    else:

        event_col3.metric(
            "Most recently opened",
            "None"
        )


    # --------------------------------------------------------
    # CURRENT ACTIVE ALERTS
    # --------------------------------------------------------

    st.markdown(
        "#### Current active alerts"
    )

    if active_alerts:

        active_df = pd.DataFrame(
            list(active_alerts.values())
        )

        st.dataframe(
            active_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "There are no active anomaly alerts at this moment."
        )


    # --------------------------------------------------------
    # HISTORICAL ALERT EVENTS
    # --------------------------------------------------------

    st.markdown(
        "#### Historical alert events"
    )

    if events:

        event_df = pd.DataFrame(events)

        filter_col, count_col = st.columns([2, 1])

        with filter_col:

            event_filter = st.selectbox(

                "Filter event history",

                [
                    "All events",
                    "ALERT OPENED",
                    "ALERT RESOLVED"
                ],

                key="event_history_filter"

            )

        with count_col:

            rows_to_show = st.selectbox(

                "Rows to display",

                [10, 25, 50, 100],

                index=1,

                key="event_history_rows"

            )

        if event_filter != "All events":

            event_df = event_df[
                event_df["Event"] == event_filter
            ]

        st.dataframe(

            event_df.tail(rows_to_show).iloc[::-1],

            use_container_width=True,

            hide_index=True

        )

        csv_data = pd.DataFrame(events).to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(

            "⬇ Download complete alert history (CSV)",

            data=csv_data,

            file_name="pipeline_alert_history.csv",

            mime="text/csv"

        )

    else:

        st.info(
            "No anomaly events have been recorded yet."
        )


# ============================================================
# 11. CONTROLLED AUTO-REFRESH
# ============================================================

# Streamlit fragments require Streamlit 1.37 or newer.
# While running, only this dashboard fragment reruns every 2 seconds.
# When paused, run_every=None disables automatic fragment reruns.

if not hasattr(st, "fragment"):

    st.error(
        "Your Streamlit version does not support st.fragment. "
        "Upgrade Streamlit with: pip install --upgrade streamlit"
    )

    st.stop()


@st.fragment(
    run_every=2 if st.session_state.simulation_running else None
)
def live_dashboard():

    if st.session_state.simulation_running:

        try:

            process_simulation_step()

        except Exception as error:

            st.session_state.simulation_running = False

            st.error(
                f"Simulation stopped because of an error: {error}"
            )

            st.exception(error)

            return

    render_dashboard()


live_dashboard()