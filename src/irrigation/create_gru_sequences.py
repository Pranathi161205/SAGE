
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler


# =====================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "irrigation"
    / "segments"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "processed"
    / "irrigation"
    / "gru"
)

MODEL_DIR = ROOT / "models" / "irrigation"

WINDOW_SIZE = 30

FEATURES = [
    "Soil Moisture 1",
    "Env Temp",
    "Humidity"
]

TARGET = "Keladi"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# =====================================================
# 2. VALIDATE CONFIGURATION
# =====================================================

if not np.isclose(
    TRAIN_RATIO + VAL_RATIO + TEST_RATIO, 1.0
):
    raise ValueError("Split ratios must add up to 1.")

if not INPUT_DIR.exists():
    raise FileNotFoundError(
        f"Segment directory not found: {INPUT_DIR}"
    )


# =====================================================
# 3. LOAD CONTINUOUS SEGMENTS
# =====================================================

print("\nLoading continuous segments...")

# Only match files such as segment_000.csv.
# Excludes segment_summary.csv.
segment_files = sorted(
    INPUT_DIR.glob("segment_[0-9]*.csv")
)

if not segment_files:
    raise FileNotFoundError(
        "No individual segment CSV files found."
    )

segments = []

for file in segment_files:

    df = pd.read_csv(
        file,
        parse_dates=["Timestamp"]
    )

    required_columns = [
        "Timestamp",
        *FEATURES,
        TARGET
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file.name} is missing columns: "
            f"{missing_columns}"
        )

    df = df[required_columns].copy()

    df = df.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    # Verify that timestamps are continuous
    differences = df["Timestamp"].diff().dropna()

    if not (
        differences == pd.Timedelta(minutes=1)
    ).all():
        raise ValueError(
            f"Non-continuous timestamps found in {file.name}"
        )

    # Store actual starting timestamp
    start_time = df["Timestamp"].iloc[0]

    segments.append((start_time, df))


# Sort segments by actual starting timestamp
segments.sort(
    key=lambda item: item[0]
)

segments = [
    df for _, df in segments
]

print("Total segment files:", len(segments))

print(
    "Total records:",
    sum(len(segment) for segment in segments)
)


# =====================================================
# 4. CHRONOLOGICAL SPLIT
# =====================================================

print("\nSplitting segments chronologically...")

total_segments = len(segments)

train_end = int(
    total_segments * TRAIN_RATIO
)

val_end = int(
    total_segments * (TRAIN_RATIO + VAL_RATIO)
)

train_segments = segments[:train_end]

val_segments = segments[
    train_end:val_end
]

test_segments = segments[val_end:]

if not train_segments or not val_segments or not test_segments:
    raise ValueError("One of the dataset splits is empty.")

print("\nSEGMENT SPLIT")
print("------------------------------")

print(
    "Training segments:",
    len(train_segments)
)

print(
    "Validation segments:",
    len(val_segments)
)

print(
    "Testing segments:",
    len(test_segments)
)

print(
    "\nTraining date range:",
    train_segments[0]["Timestamp"].min(),
    "to",
    train_segments[-1]["Timestamp"].max()
)

print(
    "Validation date range:",
    val_segments[0]["Timestamp"].min(),
    "to",
    val_segments[-1]["Timestamp"].max()
)

print(
    "Testing date range:",
    test_segments[0]["Timestamp"].min(),
    "to",
    test_segments[-1]["Timestamp"].max()
)


# =====================================================
# 5. FIT SCALER USING TRAINING DATA ONLY
# =====================================================

print("\nFitting MinMaxScaler...")

train_features = pd.concat(
    [
        segment[FEATURES]
        for segment in train_segments
    ],
    ignore_index=True
)

scaler = MinMaxScaler()

scaler.fit(train_features)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    scaler,
    MODEL_DIR / "gru_feature_scaler.pkl"
)

print("Scaler saved successfully.")


# =====================================================
# 6. CREATE GRU SEQUENCES
# =====================================================

def create_sequences(
    segment_list,
    fitted_scaler,
    window_size
):

    X = []
    y = []

    for segment in segment_list:

        feature_values = fitted_scaler.transform(
            segment[FEATURES]
        )

        target_values = (
            segment[TARGET].to_numpy(
                dtype=np.float32
            )
        )

        # Previous 30 minutes predict next-minute target
        for i in range(
            len(segment) - window_size
        ):

            input_window = feature_values[
                i:i + window_size
            ]

            next_minute_target = target_values[
                i + window_size
            ]

            X.append(input_window)

            y.append(next_minute_target)

    if not X:
        return (
            np.empty(
                (0, window_size, len(FEATURES)),
                dtype=np.float32
            ),
            np.empty((0,), dtype=np.float32)
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# =====================================================
# 7. GENERATE TRAINING, VALIDATION AND TEST DATA
# =====================================================

print("\nGenerating sequences...")

X_train, y_train = create_sequences(
    train_segments,
    scaler,
    WINDOW_SIZE
)

X_val, y_val = create_sequences(
    val_segments,
    scaler,
    WINDOW_SIZE
)

X_test, y_test = create_sequences(
    test_segments,
    scaler,
    WINDOW_SIZE
)


# =====================================================
# 8. VALIDATE GENERATED ARRAYS
# =====================================================

if len(y_train) == 0:
    raise ValueError("Training sequences are empty.")

if len(y_val) == 0:
    raise ValueError("Validation sequences are empty.")

if len(y_test) == 0:
    raise ValueError("Testing sequences are empty.")

for name, X, y in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Testing", X_test, y_test)
]:

    if X.shape[1:] != (WINDOW_SIZE, len(FEATURES)):
        raise ValueError(
            f"Unexpected {name} input shape: {X.shape}"
        )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"Invalid binary targets in {name} dataset."
        )


# =====================================================
# 9. SAVE GENERATED DATA
# =====================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR / "gru_sequences.npz"
)

np.savez_compressed(
    OUTPUT_FILE,

    X_train=X_train,
    y_train=y_train,

    X_val=X_val,
    y_val=y_val,

    X_test=X_test,
    y_test=y_test
)


# =====================================================
# 10. GENERATE DATASET REPORT
# =====================================================

def report_split(name, X, y):

    print(f"\n{name}")
    print("=" * 35)

    print("Input shape:", X.shape)

    print("Target shape:", y.shape)

    off_count = int(
        np.sum(y == 0)
    )

    on_count = int(
        np.sum(y == 1)
    )

    total = len(y)

    print("Total sequences:", total)

    print("Irrigation OFF:", off_count)

    print("Irrigation ON:", on_count)

    if total > 0:

        print(
            "OFF percentage:",
            round(off_count / total * 100, 2),
            "%"
        )

        print(
            "ON percentage:",
            round(on_count / total * 100, 2),
            "%"
        )


print("\n========== FINAL GRU DATA REPORT ==========")

report_split(
    "TRAINING DATA",
    X_train,
    y_train
)

report_split(
    "VALIDATION DATA",
    X_val,
    y_val
)

report_split(
    "TESTING DATA",
    X_test,
    y_test
)


# =====================================================
# 11. FINAL INFORMATION
# =====================================================

print("\nMODEL INPUT CONFIGURATION")
print("------------------------------")

print("Input features:", FEATURES)

print("Sequence length:", WINDOW_SIZE, "minutes")

print("Input shape:", X_train.shape[1:])

print("Target:", TARGET)

print("Prediction:", "Irrigation ON/OFF for next minute")

print("\nSaved scaler:")
print(MODEL_DIR / "gru_feature_scaler.pkl")

print("\nSaved sequence dataset:")
print(OUTPUT_FILE)

print("\nGRU SEQUENCE GENERATION COMPLETED!")
print("==========================================")
