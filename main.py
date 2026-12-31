
import os
import numpy as np
import joblib

from data.simulate_data import generate_data
from utils.preprocessing2 import (
    create_sequences,
    SEQUENCE_LENGTH
)
from models.lstm_model import build_model

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_DIR = "models_saved"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lstm_model.keras"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)

np.random.seed(42)


# ==========================================
# GENERATE DATA
# ==========================================

print("Generating pipeline sensor data...")

df = generate_data(
    n=2000,
    episodes=30,
    seed=42
)

print("Dataset shape:", df.shape)

print("\nSections represented:")
print(df["section"].value_counts())


# ==========================================
# SPLIT BY EPISODE
# ==========================================

episode_ids = sorted(df["episode_id"].unique())

split_index = int(len(episode_ids) * 0.8)

train_ids = episode_ids[:split_index]
val_ids = episode_ids[split_index:]

train_df = df[
    df["episode_id"].isin(train_ids)
].copy()

val_df = df[
    df["episode_id"].isin(val_ids)
].copy()


# ==========================================
# PREPROCESSING
# ==========================================

print("\nPreparing training sequences...")

X_train, y_train, scaler = create_sequences(
    train_df,
    seq_length=SEQUENCE_LENGTH,
    fit_scaler=True
)

X_val, y_val, _ = create_sequences(
    val_df,
    scaler=scaler,
    seq_length=SEQUENCE_LENGTH
)


print("Training input shape:", X_train.shape)
print("Training target shape:", y_train.shape)

print("Validation input shape:", X_val.shape)
print("Validation target shape:", y_val.shape)


# ==========================================
# BUILD LSTM MODEL
# ==========================================

print("\nBuilding LSTM model...")

model = build_model()

model.summary()


# ==========================================
# TRAINING CALLBACKS
# ==========================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001
)


# ==========================================
# TRAIN LSTM
# ==========================================

print("\nTraining LSTM...")

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=30,
    batch_size=64,

    callbacks=[
        early_stopping,
        reduce_lr
    ],

    shuffle=True,
    verbose=1
)


# ==========================================
# EVALUATE MODEL
# ==========================================

print("\nEvaluating LSTM...")

loss, mae = model.evaluate(
    X_val,
    y_val,
    verbose=0
)

print(f"Validation Loss: {loss:.6f}")
print(f"Validation MAE: {mae:.6f}")

print(
    f"Validation MAE Percentage: {mae * 100:.2f}%"
)


# ==========================================
# SAVE MODEL AND SCALER
# ==========================================

model.save(MODEL_PATH)

joblib.dump(
    scaler,
    SCALER_PATH
)

print("\nLSTM model saved!")
print("Scaler saved!")

print("\nTraining completed successfully!")
