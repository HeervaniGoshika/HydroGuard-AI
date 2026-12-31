# HydroGuard AI

### AI-Based Pipeline Leak Detection & Predictive Maintenance System

HydroGuard AI is an AI-powered pipeline monitoring and decision-support project that combines **Digital Twin simulation**, **LSTM-based leak severity prediction**, **Isolation Forest anomaly detection**, and **Deep Q-Network (DQN) reinforcement learning**.

The system simulates pipeline sensor readings across multiple pipeline sections, detects abnormal operating behaviour, estimates leak severity, helps identify the affected section, and recommends response actions through an interactive Streamlit dashboard.

> **Note:** This project is a simulation and research/portfolio implementation. It is not a certified industrial safety system and should not be connected to or used to control real pipeline infrastructure.

---

## Key Features

- **Digital Twin simulation:** Simulates pipeline sections and sensor measurements such as pressure, flow, and temperature.
- **LSTM-based leak severity prediction:** Uses sequences of sensor readings to estimate leak severity.
- **Isolation Forest anomaly detection:** Identifies unusual sensor behaviour that may indicate a developing pipeline issue.
- **Section-wise monitoring:** Monitors simulated pipeline sections (A, B, and C) and supports leak localization.
- **DQN reinforcement learning:** Selects a recommended response action based on the environment state.
- **Interactive Streamlit dashboard:** Displays sensor trends, monitoring indicators, predictions, anomaly information, and recommended actions.
- **Evaluation and diagnostics:** Includes scripts for robustness checks and investigation of pre-leak false alarms.

## System Architecture

```text
             Digital Twin Simulation
                       |
                       v
          Pressure / Flow / Temperature
                       |
                       v
             Sensor Data Processing
                       |
          +------------+------------+
          |                         |
          v                         v
   LSTM Severity Prediction   Isolation Forest
          |                   Anomaly Detection
          |                         |
          +------------+------------+
                       |
                       v
            Pipeline Monitoring /
               Section Analysis
                       |
                       v
             DQN Decision Agent
                       |
                       v
           Recommended Response
                       |
                       v
             Streamlit Dashboard
```

## Models and Components

### 1. Digital Twin

The Digital Twin simulates pipeline behaviour across sections A, B, and C. It generates sensor values such as pressure, flow, and temperature and can simulate leak conditions for monitoring and evaluation.

### 2. LSTM – Leak Severity Prediction

The Long Short-Term Memory (LSTM) network processes sequences of sensor readings. It is used to predict leak severity from the temporal patterns in the simulated pipeline data.

### 3. Isolation Forest – Anomaly Detection

Isolation Forest is an unsupervised machine learning algorithm used to identify unusual sensor behaviour. Its output indicates whether an observation is considered normal or anomalous; it is not itself a leak-severity prediction.

### 4. DQN – Reinforcement Learning

A Deep Q-Network agent selects a recommended action from the simulated environment state. The action set includes:

| Action | Description |
|---|---|
| 0 | Do Nothing |
| 1 | Reduce Pressure |
| 2 | Close Valve A |
| 3 | Close Valve B |
| 4 | Emergency Shutdown |

These are simulated decision-support actions, not commands for real equipment.

## Project Structure

The following is the intended structure. Adjust filenames if your local project differs.

```text
HydroGuard-AI/
├── app/
│   └── dashboard.py
├── data/
│   └── simulate_data.py
├── environment/
│   ├── digital_twin.py
│   └── pipeline_env.py
├── models/
│   ├── anomaly_detector.py
│   ├── dqn_agent.py
│   └── lstm_model.py
├── models_saved/
│   ├── anomaly_model.pkl
│   ├── dqn_model.pth
│   ├── lstm_model.keras
│   └── scaler.pkl
├── utils/
│   └── preprocessing.py
├── main.py
├── train_rl.py
├── evaluate_robustness.py
├── diagnose_pre_leak_false_alarms.py
├── requirements.txt
└── README.md
```

## Tech Stack

- **Language:** Python
- **Machine Learning:** scikit-learn
- **Deep Learning:** TensorFlow / Keras, PyTorch
- **Reinforcement Learning:** Deep Q-Network (DQN), Gym/Gymnasium environment
- **Data Processing:** Pandas, NumPy
- **Visualization and Dashboard:** Matplotlib, Streamlit
- **Model Persistence:** Joblib and framework model serialization

## Getting Started

### Prerequisites

- Python 3.10 or a compatible version for the dependencies in `requirements.txt`
- Git
- The project source files

### 1. Clone the repository

Replace `<your-username>` with your GitHub username.

```bash
git clone https://github.com/<your-username>/hydroguard-ai.git
cd hydroguard-ai
```

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```bash
python -m venv myenv
myenv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare trained model files

The dashboard expects the model artifacts used by your current implementation to be available under `models_saved/`, including the relevant LSTM, scaler, DQN, and anomaly-detection files.

If these artifacts are not included in the repository, train or generate them using the project's training scripts before starting the dashboard. Check the paths and filenames in the code and update this README if your actual artifact names differ.

### 5. Run the project

Run the data/model training entry point if required by your implementation:

```bash
python main.py
```

Train the reinforcement learning agent if required:

```bash
python train_rl.py
```

Launch the dashboard:

```bash
streamlit run app/dashboard.py
```

Open the local URL printed by Streamlit in your browser.

## Dashboard

The Streamlit dashboard is designed to present:

- Pipeline sensor readings and trends
- Section-wise monitoring for A, B, and C
- LSTM leak-severity predictions
- Isolation Forest anomaly results and scores
- DQN-recommended response actions
- Monitoring alerts and simulation controls

The exact dashboard elements depend on the current implementation in `app/dashboard.py`.

## Evaluation and Diagnostics

The repository includes evaluation and diagnostic scripts for investigating system behaviour. For example:

```bash
python evaluate_robustness.py
python diagnose_pre_leak_false_alarms.py
```

These scripts can help assess behaviour under different simulated conditions, such as sensor noise, small leaks, observation windows, and false alarms. Results depend on the configuration, data, random seed, and model artifacts used. Do not treat a metric from one simulation run as a guarantee of real-world performance.

## Future Enhancements

- Integrate real or replayed industrial sensor datasets.
- Add model and data versioning with an MLOps workflow.
- Improve explainability for anomaly and severity predictions.
- Expand testing across more operating conditions and simulated fault types.
- Add secure, read-only telemetry integrations for controlled demonstrations.
- Evaluate deployment and monitoring workflows before any real-world use.

## Disclaimer

HydroGuard AI is an educational and portfolio project based on simulated pipeline data. Its predictions and recommended actions are intended for demonstration and decision-support research only. They must not be used as the sole basis for operational, maintenance, or emergency decisions in real pipeline systems.

## Author

**Heervani Goshika**

AI / Machine Learning | Deep Learning | Reinforcement Learning | Predictive Maintenance

---

If you find this project useful, feel free to star the repository.
