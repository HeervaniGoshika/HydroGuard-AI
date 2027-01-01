
import os

import joblib
import numpy as np
import pandas as pd

from data.simulate_data import generate_data
from models.anomaly_detector import PipelineAnomalyDetector

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

MODEL_DIR = "models_saved"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "anomaly_model.pkl"
)

SECTION_REPORT_PATH = os.path.join(
    MODEL_DIR,
    "anomaly_evaluation_report.csv"
)

LOCALIZATION_REPORT_PATH = os.path.join(
    MODEL_DIR,
    "localization_evaluation_report.csv"
)

LOCALIZATION_PREDICTIONS_PATH = os.path.join(
    MODEL_DIR,
    "localization_predictions.csv"
)

MATRIX_DIR = os.path.join(
    MODEL_DIR,
    "confusion_matrices"
)

FEATURES = [
    "pressure",
    "flow",
    "temperature"
]

SECTIONS = ["A", "B", "C"]

LOCALIZATION_LABELS = [
    "A",
    "B",
    "C",
    "No Detection"
]

# Keep contamination unchanged for a fair comparison.
CONTAMINATION = 0.03

# V2 DATASET CONFIGURATION
EPISODES = 300
SAMPLES_PER_EPISODE = 1000

TEST_SIZE = 0.20
RANDOM_STATE = 42

EXPECTED_EPISODES_PER_SECTION = EPISODES // 3

EXPECTED_TEST_PER_SECTION = int(
    EXPECTED_EPISODES_PER_SECTION * TEST_SIZE
)

EXPECTED_TRAIN_PER_SECTION = (
    EXPECTED_EPISODES_PER_SECTION
    - EXPECTED_TEST_PER_SECTION
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MATRIX_DIR, exist_ok=True)


# ==================================================
# 2. GENERATE DATA
# ==================================================

print("\n========== GENERATING PIPELINE DATA ==========")

df = generate_data(
    n=SAMPLES_PER_EPISODE,
    episodes=EPISODES,
    seed=RANDOM_STATE
)

print("\nDataset shape:", df.shape)

print("\nSection distribution:")
print(df["section"].value_counts())

episode_labels = (
    df.groupby("episode_id")["leak_section"]
    .first()
)

print("\nActual leaking section distribution:")
print(episode_labels.value_counts())

print("\nActual normal/anomaly distribution:")

print(
    df["severity"]
    .gt(0)
    .value_counts()
    .rename(
        index={
            False: "Normal",
            True: "Anomaly"
        }
    )
)


# ==================================================
# 3. VALIDATE DATASET
# ==================================================

print("\n========== DATASET VALIDATION ==========")

required_columns = (
    FEATURES
    + [
        "severity",
        "section",
        "leak_section",
        "episode_id",
        "time_step",
        "leak_start"
    ]
)

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():

    raise ValueError(
        "Dataset contains missing values."
    )

# Validate total episode count.

if df["episode_id"].nunique() != EPISODES:

    raise ValueError(
        "Generated episode count does not match configuration."
    )

# Every episode must contain all three sections.

section_counts = (
    df.groupby("episode_id")["section"]
    .nunique()
)

if not (section_counts == 3).all():

    raise ValueError(
        "Every episode must contain Sections A, B and C."
    )

# Every episode must have exactly one actual leak section.

leak_section_counts = (
    df.groupby("episode_id")["leak_section"]
    .nunique()
)

if not (leak_section_counts == 1).all():

    raise ValueError(
        "Each episode must have exactly one leak section."
    )

# Validate that all three leak sections have equal episodes.

leak_distribution = (
    episode_labels
    .value_counts()
    .reindex(SECTIONS, fill_value=0)
)

print("\nBalanced leak-section distribution:")
print(leak_distribution)

if not (
    leak_distribution == EXPECTED_EPISODES_PER_SECTION
).all():

    raise ValueError(
        "Dataset does not have balanced leak-section episodes."
    )

# Validate that only the selected section has anomaly labels.

for episode_id, episode_df in df.groupby("episode_id"):

    actual_section = (
        episode_df["leak_section"].iloc[0]
    )

    anomalous_sections = episode_df.loc[
        episode_df["severity"] > 0,
        "section"
    ].unique()

    if not np.array_equal(
        np.sort(anomalous_sections),
        np.array([actual_section])
    ):

        raise ValueError(
            f"Incorrect leak labels in episode {episode_id}"
        )

print("\nDataset validation successful!")


# ==================================================
# 4. SPLIT DATA BY EPISODE
# ==================================================

print("\n========== SPLITTING DATA ==========")

episode_ids = episode_labels.index.to_numpy()

train_ids, test_ids = train_test_split(
    episode_ids,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=episode_labels.reindex(
        episode_ids
    ).to_numpy()
)

train_df = df[
    df["episode_id"].isin(train_ids)
].copy()

test_df = df[
    df["episode_id"].isin(test_ids)
].copy()

print("\n========== DATA SPLIT ==========")

print("Total episodes:", len(episode_ids))
print("Training episodes:", len(train_ids))
print("Testing episodes:", len(test_ids))

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))


# ==================================================
# 4A. VALIDATE BALANCED TRAIN/TEST SPLIT
# ==================================================

train_distribution = (
    train_df.groupby("episode_id")["leak_section"]
    .first()
    .value_counts()
    .reindex(SECTIONS, fill_value=0)
)

test_distribution = (
    test_df.groupby("episode_id")["leak_section"]
    .first()
    .value_counts()
    .reindex(SECTIONS, fill_value=0)
)

print("\nBalanced training distribution:")
print(train_distribution)

print("\nBalanced testing distribution:")
print(test_distribution)

if not (
    train_distribution == EXPECTED_TRAIN_PER_SECTION
).all():

    raise ValueError(
        "Training episodes are not balanced. "
        f"Expected {EXPECTED_TRAIN_PER_SECTION} per section."
    )

if not (
    test_distribution == EXPECTED_TEST_PER_SECTION
).all():

    raise ValueError(
        "Testing episodes are not balanced. "
        f"Expected {EXPECTED_TEST_PER_SECTION} per section."
    )

if set(train_ids).intersection(set(test_ids)):

    raise ValueError(
        "Data leakage detected: train and test episodes overlap."
    )

print("\nTrain/test split validation successful!")


# ==================================================
# 5. TRAIN SECTION-WISE MODELS
# ==================================================

detectors = {}

print("\n========== MODEL TRAINING ==========")

for section in SECTIONS:

    print(f"\nTraining Section {section} model...")

    # Only normal training observations are used.

    normal_data = train_df[
        (train_df["section"] == section)
        &
        (train_df["severity"] == 0)
    ]

    X_train = normal_data[FEATURES]

    if X_train.empty:

        raise ValueError(
            f"No normal training data for Section {section}"
        )

    detector = PipelineAnomalyDetector(
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE
    )

    detector.train(X_train)

    detectors[section] = detector

    print(
        "Normal training samples:",
        len(X_train)
    )


# ==================================================
# 6. SECTION-WISE BINARY EVALUATION
# ==================================================

print("\n========== SECTION-WISE EVALUATION ==========")

section_results = []

all_actual = []
all_predicted = []

# Store test predictions for localization evaluation.

test_predictions = {}

for section in SECTIONS:

    print("\n" + "=" * 50)
    print(f"SECTION {section} EVALUATION")
    print("=" * 50)

    section_test = test_df[
        test_df["section"] == section
    ].copy()

    section_test = section_test.sort_values(
        ["episode_id", "time_step"]
    )

    X_test = section_test[FEATURES]

    # Actual labels:
    # 0 = Normal
    # 1 = Anomaly

    y_true = (
        section_test["severity"] > 0
    ).astype(int).to_numpy()

    # Detector output:
    # 1 = Normal
    # -1 = Anomaly

    raw_predictions = detectors[section].predict(
        X_test
    )

    # Convert to:
    # 0 = Normal
    # 1 = Anomaly

    y_pred = (
        raw_predictions == -1
    ).astype(int)

    anomaly_scores = np.asarray(
        detectors[section].anomaly_score(X_test)
    ).reshape(-1)

    # Save predictions with episode identifiers.

    prediction_df = section_test[
        [
            "episode_id",
            "time_step",
            "section",
            "leak_section",
            "leak_start",
            "severity"
        ]
    ].copy()

    prediction_df["actual_label"] = y_true
    prediction_df["predicted_label"] = y_pred
    prediction_df["anomaly_score"] = anomaly_scores

    test_predictions[section] = prediction_df

    # ----------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0
        )
    )

    # Save section confusion matrix.

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Anomaly"],
        columns=["Predicted Normal", "Predicted Anomaly"]
    )

    cm_path = os.path.join(
        MATRIX_DIR,
        f"section_{section}_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    # ----------------------------------------------
    # METRICS
    # ----------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    print("Accuracy :", f"{accuracy:.4f}")
    print("Precision:", f"{precision:.4f}")
    print("Recall   :", f"{recall:.4f}")
    print("F1-score :", f"{f1:.4f}")

    print("\nAdditional evaluation:")

    print("True Positives :", tp)
    print("True Negatives :", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)

    section_results.append({

        "Section": section,

        "Test Samples": len(y_true),

        "Normal Samples": int(
            np.sum(y_true == 0)
        ),

        "Anomaly Samples": int(
            np.sum(y_true == 1)
        ),

        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,

        "True Positives": tp,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn

    })

    all_actual.extend(y_true.tolist())
    all_predicted.extend(y_pred.tolist())


# ==================================================
# 7. OVERALL BINARY EVALUATION
# ==================================================

print("\n========== OVERALL BINARY EVALUATION ==========")

overall_cm = confusion_matrix(
    all_actual,
    all_predicted,
    labels=[0, 1]
)

print("\nOverall Confusion Matrix:")
print(overall_cm)

print("\nOverall Classification Report:")

print(
    classification_report(
        all_actual,
        all_predicted,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    )
)

overall_cm_df = pd.DataFrame(
    overall_cm,
    index=["Actual Normal", "Actual Anomaly"],
    columns=["Predicted Normal", "Predicted Anomaly"]
)

overall_cm_df.to_csv(
    os.path.join(
        MATRIX_DIR,
        "overall_binary_confusion_matrix.csv"
    )
)


# ==================================================
# 8. EPISODE-LEVEL LEAK LOCALIZATION
# ==================================================

print("\n========== LEAK LOCALIZATION EVALUATION ==========")

localization_results = []

localization_actual = []
localization_predicted = []

# Each test episode contains all three sections.
# Evaluate only after the actual leak has started.

for episode_id in sorted(test_ids):

    episode_rows = test_df[
        test_df["episode_id"] == episode_id
    ]

    actual_section = (
        episode_rows["leak_section"].iloc[0]
    )

    leak_start = int(
        episode_rows["leak_start"].iloc[0]
    )

    section_detection_rates = {}
    section_mean_scores = {}
    section_anomaly_counts = {}

    for section in SECTIONS:

        section_predictions = test_predictions[section]

        active_predictions = section_predictions[
            (
                section_predictions["episode_id"]
                == episode_id
            )
            &
            (
                section_predictions["time_step"]
                >= leak_start
            )
        ]

        if active_predictions.empty:

            raise ValueError(
                f"No active test readings for episode {episode_id}, "
                f"section {section}"
            )

        anomaly_count = int(
            active_predictions["predicted_label"].sum()
        )

        total_count = len(active_predictions)

        detection_rate = (
            anomaly_count / total_count
        )

        mean_score = float(
            active_predictions["anomaly_score"].mean()
        )

        section_anomaly_counts[section] = anomaly_count

        section_detection_rates[section] = detection_rate

        section_mean_scores[section] = mean_score

    # Choose the section with the highest anomaly rate.
    # If rates tie, choose the lowest average decision score.

    max_detection_rate = max(
        section_detection_rates.values()
    )

    if max_detection_rate == 0:

        predicted_section = "No Detection"

    else:

        candidates = [
            section
            for section in SECTIONS
            if np.isclose(
                section_detection_rates[section],
                max_detection_rate
            )
        ]

        predicted_section = min(
            candidates,
            key=lambda section: section_mean_scores[section]
        )

    localization_actual.append(actual_section)

    localization_predicted.append(predicted_section)

    localization_results.append({

        "Episode ID": episode_id,

        "Actual Leak Section": actual_section,

        "Predicted Leak Section": predicted_section,

        "Correct Localization": (
            predicted_section == actual_section
        ),

        "A Detection Rate": section_detection_rates["A"],
        "B Detection Rate": section_detection_rates["B"],
        "C Detection Rate": section_detection_rates["C"],

        "A Anomaly Count": section_anomaly_counts["A"],
        "B Anomaly Count": section_anomaly_counts["B"],
        "C Anomaly Count": section_anomaly_counts["C"],

        "A Mean Score": section_mean_scores["A"],
        "B Mean Score": section_mean_scores["B"],
        "C Mean Score": section_mean_scores["C"]

    })


# ==================================================
# 9. LOCALIZATION CONFUSION MATRIX
# ==================================================

print("\nLocalization Confusion Matrix:")

localization_cm = confusion_matrix(
    localization_actual,
    localization_predicted,
    labels=LOCALIZATION_LABELS
)

localization_cm_df = pd.DataFrame(
    localization_cm,
    index=[
        f"Actual {label}"
        for label in LOCALIZATION_LABELS
    ],
    columns=[
        f"Predicted {label}"
        for label in LOCALIZATION_LABELS
    ]
)

print(localization_cm_df)

localization_cm_df.to_csv(
    os.path.join(
        MATRIX_DIR,
        "localization_confusion_matrix.csv"
    )
)


# ==================================================
# 10. LOCALIZATION METRICS
# ==================================================

localization_accuracy = accuracy_score(
    localization_actual,
    localization_predicted
)

# Full report includes No Detection as a separate class.

full_localization_report = classification_report(
    localization_actual,
    localization_predicted,
    labels=LOCALIZATION_LABELS,
    target_names=[
        "Section A",
        "Section B",
        "Section C",
        "No Detection"
    ],
    output_dict=True,
    zero_division=0
)

print("\nLocalization Classification Report:")

print(
    classification_report(
        localization_actual,
        localization_predicted,
        labels=LOCALIZATION_LABELS,
        target_names=[
            "Section A",
            "Section B",
            "Section C",
            "No Detection"
        ],
        zero_division=0
    )
)

# Calculate macro metrics across A, B and C only.
# No Detection remains visible in the full report,
# but does not become a fourth physical pipeline section.

section_localization_report = classification_report(
    localization_actual,
    localization_predicted,
    labels=SECTIONS,
    target_names=[
        "Section A",
        "Section B",
        "Section C"
    ],
    output_dict=True,
    zero_division=0
)

localization_macro_precision = (
    section_localization_report["macro avg"]["precision"]
)

localization_macro_recall = (
    section_localization_report["macro avg"]["recall"]
)

localization_macro_f1 = (
    section_localization_report["macro avg"]["f1-score"]
)

no_detection_count = sum(
    prediction == "No Detection"
    for prediction in localization_predicted
)

correct_localizations = sum(
    actual == predicted
    for actual, predicted in zip(
        localization_actual,
        localization_predicted
    )
)

print("\n========== LOCALIZATION SUMMARY ==========")

print(
    "Exact Localization Accuracy:",
    f"{localization_accuracy * 100:.2f}%"
)

print(
    "Correct Localizations:",
    f"{correct_localizations}/{len(localization_actual)}"
)

print(
    "Macro Precision:",
    f"{localization_macro_precision:.4f}"
)

print(
    "Macro Recall:",
    f"{localization_macro_recall:.4f}"
)

print(
    "Macro F1-score:",
    f"{localization_macro_f1:.4f}"
)

print(
    "No Detection Episodes:",
    no_detection_count
)

print(
    "Total Test Episodes:",
    len(localization_actual)
)


# ==================================================
# 10A. SAVE LOCALIZATION PREDICTIONS
# ==================================================

localization_df = pd.DataFrame(
    localization_results
)

localization_df.to_csv(
    LOCALIZATION_PREDICTIONS_PATH,
    index=False
)


# ==================================================
# 10B. SAVE LOCALIZATION SUMMARY
# ==================================================

localization_summary_df = pd.DataFrame({

    "Metric": [

        "Exact Localization Accuracy",

        "Correct Localizations",

        "Macro Precision",

        "Macro Recall",

        "Macro F1 Score",

        "No Detection Episodes",

        "Total Test Episodes"

    ],

    "Value": [

        localization_accuracy,

        correct_localizations,

        localization_macro_precision,

        localization_macro_recall,

        localization_macro_f1,

        no_detection_count,

        len(localization_actual)

    ]

})

localization_summary_df.to_csv(
    LOCALIZATION_REPORT_PATH,
    index=False
)


# ==================================================
# 11. SAVE SECTION-WISE EVALUATION REPORT
# ==================================================

evaluation_df = pd.DataFrame(
    section_results
)

evaluation_df.to_csv(
    SECTION_REPORT_PATH,
    index=False
)

print("\n========== SECTION-WISE COMPARISON ==========")

print(
    evaluation_df[
        [
            "Section",
            "Test Samples",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
    ].to_string(index=False)
)


# ==================================================
# 12. SAVE TRAINED MODELS
# ==================================================

joblib.dump(
    detectors,
    MODEL_PATH
)

print("\n========== FILES SAVED ==========")

print("Section evaluation:", SECTION_REPORT_PATH)

print("Localization evaluation:", LOCALIZATION_REPORT_PATH)

print("Localization predictions:", LOCALIZATION_PREDICTIONS_PATH)

print("Confusion matrices:", MATRIX_DIR)

print("Trained models:", MODEL_PATH)

print("\nAll three anomaly detection models saved!")

print("\nTraining and evaluation completed!")
