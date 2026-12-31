# 🚀 HydroGuard AI -- AI-Based Pipeline Leak Detection & Predictive Maintenance System

**HydroGuard AI** is an intelligent AI-powered pipeline monitoring and
predictive maintenance system designed for oil and gas pipeline
infrastructure.

This project combines **Deep Learning, Machine Learning, Reinforcement
Learning, and Digital Twin simulation** to detect abnormal pipeline
behaviour, predict leak severity, localize potential leak sections, and
recommend corrective actions.

The system monitors three pipeline sections (A, B, and C) using
simulated pressure, flow rate, and temperature sensor readings.

------------------------------------------------------------------------

## ✨ Key Features

-   🏭 **Digital Twin Simulation** -- Simulates pipeline behaviour
    across multiple sections.
-   📉 **LSTM-Based Leak Severity Prediction** -- Predicts leak severity
    using historical sensor sequences.
-   🚨 **Isolation Forest Anomaly Detection** -- Identifies abnormal
    sensor behaviour and potential pipeline disturbances.
-   📍 **Leak Localization** -- Identifies the pipeline section
    associated with detected anomalies.
-   🤖 **DQN Reinforcement Learning** -- Recommends pipeline control
    actions based on the observed environment state.
-   🔔 **Stable Anomaly Alerts** -- Uses consecutive anomalous and
    normal readings to reduce noisy alert transitions.
-   📊 **Interactive Streamlit Dashboard** -- Displays sensor readings,
    pipeline health, anomaly alerts, trends, and AI predictions.
-   🧪 **Model Evaluation** -- Includes false-positive analysis,
    robustness testing, and small-leak evaluation.

------------------------------------------------------------------------

## 🏗️ System Architecture

``` text
          Digital Twin Simulation
                    |
                    v
       Pipeline Sensor Readings
       (Pressure, Flow, Temperature)
                    |
          +---------+---------+
          |         |         |
          v         v         v
        LSTM   Isolation    DQN
       Model    Forest     Agent
          |         |         |
          v         v         v
       Leak     Anomaly    Recommended
      Severity  Detection    Action
          |         |
          +----+----+
               |
               v
       Pipeline Monitoring
          & Localization
               |
               v
       Streamlit Dashboard
               |
               v
       Alerts, Trends and
        AI Decision Support
```

------------------------------------------------------------------------

## 🧠 AI and Machine Learning Components

### 1. LSTM -- Leak Severity Prediction

-   Uses sequential pipeline sensor readings.
-   Processes pressure, flow, and temperature features.
-   Uses historical sensor patterns to predict leak severity.
-   Implemented using TensorFlow/Keras.

### 2. Isolation Forest -- Anomaly Detection

-   Detects unusual pipeline sensor behaviour.
-   Uses section-wise anomaly detection models for Sections A, B, and C.
-   Identifies abnormal readings using anomaly scores.
-   Implemented using Scikit-learn.

### 3. DQN -- Reinforcement Learning

-   Uses Deep Q-Networks to learn pipeline control decisions.
-   Evaluates the pipeline environment state.
-   Selects actions based on learned Q-values.

**Available actions:**

  Action   Description
  -------- --------------------
  0        Do Nothing
  1        Reduce Pressure
  2        Close Valve A
  3        Close Valve B
  4        Emergency Shutdown

Implemented using PyTorch.

### 4. Digital Twin

-   Simulates three pipeline sections.
-   Generates pressure, flow, and temperature readings.
-   Simulates leak conditions and sensor variations.
-   Provides a controlled environment for testing AI models.

------------------------------------------------------------------------

## 🏗️ Project Structure

``` text
hydroguard-ai/
│
├── app/
│   └── dashboard.py
│
├── data/
│   └── simulate_data.py
│
├── environment/
│   ├── digital_twin.py
│   └── pipeline_env.py
│
├── models/
│   ├── anomaly_detector.py
│   ├── lstm_model.py
│   └── dqn_agent.py
│
├── models_saved/
│   ├── lstm_model.keras
│   ├── scaler.pkl
│   ├── dqn_model.pth
│   └── anomaly_model.pkl
│
├── utils/
│   └── preprocessing2.py
│
├── main.py
├── train_rl.py
├── evaluate_robustness.py
├── diagnose_pre_leak_false_alarms.py
├── requirements.txt
└── README.md
```

*Note: This structure highlights the main project components. Adjust
filenames to match the actual files in your repository. Additional
diagnostic scripts and evaluation output folders may also be present.*

------------------------------------------------------------------------

## 🛠️ Tech Stack

  Category                 Technologies
  ------------------------ --------------------------
  Programming Language     Python
  Machine Learning         Scikit-learn
  Deep Learning            TensorFlow, Keras, LSTM
  Reinforcement Learning   DQN, PyTorch
  Anomaly Detection        Isolation Forest
  Data Processing          Pandas, NumPy
  Visualization            Matplotlib
  Dashboard                Streamlit
  Model Persistence        Joblib, Pickle, Keras
  Environment Simulation   Custom Digital Twin, Gym

------------------------------------------------------------------------

## 🚀 Setup and Installation

### 1. Clone Repository

Replace `YOUR_USERNAME` with your GitHub username.

``` bash
git clone https://github.com/YOUR_USERNAME/hydroguard-ai.git
cd hydroguard-ai
```

### 2. Create a Virtual Environment

**Windows**

``` bash
python -m venv myenv
myenv\Scripts\activate
```

**macOS/Linux**

``` bash
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install Dependencies

``` bash
pip install -r requirements.txt
```

### 4. Train the Models

Train the LSTM model using the training pipeline:

``` bash
python main.py
```

Train the DQN reinforcement learning agent:

``` bash
python train_rl.py
```

The trained model artifacts should be saved in the `models_saved/`
directory.

The Isolation Forest models and their scaler must also be trained and
saved using the corresponding anomaly detection training pipeline.

**Note:** If the required pretrained model files are already available,
you can use them without retraining. Check that the saved filenames and
paths match those expected by the dashboard.

### 5. Run the Streamlit Dashboard

``` bash
streamlit run app/dashboard.py
```

Open the local URL displayed in your terminal, usually:

``` text
http://localhost:8501
```

------------------------------------------------------------------------

## 🖥️ Dashboard Features

The interactive dashboard provides:

-   Individual monitoring of pipeline Sections A, B, and C.
-   Real-time simulated pressure, flow, and temperature readings.
-   Sensor trend visualizations.
-   LSTM-based leak severity predictions.
-   Isolation Forest anomaly scores and detection status.
-   Section-wise anomaly alerts and leak localization.
-   DQN-based recommended pipeline actions.
-   Alert event history and monitoring status.
-   Manual Start, Pause, and Reset simulation controls.

------------------------------------------------------------------------

## 🧪 Model Evaluation and Testing

The project includes diagnostic and evaluation scripts to assess model
reliability.

### False-Positive Analysis

``` bash
python diagnose_pre_leak_false_alarms.py
```

Evaluates false alarms under different sensor disturbances, including:

-   Clean sensor readings.
-   Random sensor spikes.
-   Sensor drift.
-   Missing readings.
-   Combined disturbances.

### Robustness Evaluation

``` bash
python evaluate_robustness.py
```

Evaluates detection performance under different simulation conditions
and random seeds.

Key evaluation metrics include:

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   False-positive rate
-   Detection delay
-   Leak localization accuracy

### Small Leak Testing

Small-leak evaluation assesses how effectively the anomaly detection
system identifies less severe leaks. Refer to the relevant evaluation
scripts and their output for the tested scenarios and results.

------------------------------------------------------------------------

## 🎯 Project Objectives

1.  Detect abnormal pipeline operating conditions.
2.  Predict potential leak severity from sequential sensor readings.
3.  Identify the pipeline section associated with anomalies.
4.  Recommend appropriate pipeline control actions using reinforcement
    learning.
5.  Reduce false-positive alerts through stable alert confirmation.
6.  Evaluate model performance under different simulated operating
    conditions.

------------------------------------------------------------------------

## 🔮 Future Enhancements

-   Integration with real-time IoT pipeline sensors.
-   MQTT-based sensor data streaming.
-   Advanced explainable AI for anomaly detection.
-   More robust small-leak detection.
-   Improved reinforcement learning policies.
-   Cloud deployment and centralized pipeline monitoring.
-   Advanced predictive maintenance analytics.

------------------------------------------------------------------------

## ⚠️ Disclaimer

HydroGuard AI currently uses a simulated Digital Twin environment and
trained machine learning models for experimentation and demonstration.

It is intended for educational and research purposes and is **not a
certified industrial pipeline safety or control system**. DQN
recommendations should not be used to operate real pipeline
infrastructure without extensive validation and appropriate safety
engineering.

------------------------------------------------------------------------

## 👩‍💻 Author

**Heervani Goshika**

AI/ML Engineer \| Python \| Deep Learning \| Machine Learning \|
Reinforcement Learning

------------------------------------------------------------------------

⭐ If you find this project interesting, consider giving it a star!
