
from pathlib import Path
import pandas as pd

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "raw" /
    "IoT-based Smart Irrigation Dataset" /
    "potted_plant_irrigation.xlsx"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" /
    "irrigation" /
    "keladi_irrigation_clean.csv"
)

# ---------------------------------------
# 2. LOAD DATASET
# ---------------------------------------

print("Loading Keladi irrigation dataset...")

df = pd.read_excel(
    INPUT_FILE,
    sheet_name="Data"
)

print("Original dataset shape:", df.shape)

# ---------------------------------------
# 3. SELECT REQUIRED COLUMNS
# ---------------------------------------

columns = [
    "Timestamp",
    "Soil Moisture 1",
    "Env Temp",
    "Humidity",
    "Keladi"
]

df = df[columns].copy()

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

features = [
    "Soil Moisture 1",
    "Env Temp",
    "Humidity"
]

for col in features + ["Keladi"]:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.dropna(subset=["Timestamp"])
df = df.sort_values("Timestamp").reset_index(drop=True)

# ---------------------------------------
# 4. HANDLE INVALID SENSOR VALUES
# ---------------------------------------

# Soil moisture must be between 0 and 100
df.loc[
    ~df["Soil Moisture 1"].between(0, 100),
    "Soil Moisture 1"
] = float("nan")

# Environmental temperature range
df.loc[
    ~df["Env Temp"].between(1, 50),
    "Env Temp"
] = float("nan")

# Relative humidity range
df.loc[
    ~df["Humidity"].between(0, 100),
    "Humidity"
] = float("nan")

# Known DHT sensor failure pattern
sensor_failure = (
    (df["Env Temp"] < 1) &
    (df["Humidity"] == 0)
)

df.loc[sensor_failure, features] = float("nan")

# ---------------------------------------
# 5. HANDLE SUSPICIOUS SENSOR JUMPS
# ---------------------------------------

jump_limits = {
    "Soil Moisture 1": 10,
    "Env Temp": 5,
    "Humidity": 15
}

for col, limit in jump_limits.items():

    change = df[col].diff().abs()

    suspicious = change > limit

    df.loc[suspicious, col] = float("nan")

# ---------------------------------------
# 6. FILL SHORT MISSING GAPS
# ---------------------------------------

df[features] = df[features].interpolate(
    method="linear",
    limit=5,
    limit_area="inside"
)

# ---------------------------------------
# 7. HANDLE TARGET LABELS
# ---------------------------------------

# Keep only valid irrigation labels.
# Missing target values are NOT filled.
df = df[df["Keladi"].isin([0, 1])].copy()

# Remove rows with remaining missing sensor values
df = df.dropna(subset=features)

# ---------------------------------------
# 8. SAVE CLEANED DATASET
# ---------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ---------------------------------------
# 9. GENERATE CLEANING REPORT
# ---------------------------------------

print("\n========== CLEANING REPORT ==========")

print("Original records:", len(pd.read_excel(
    INPUT_FILE,
    sheet_name="Data",
    usecols=["Timestamp"]
)))

print("Cleaned records:", len(df))

print("\nMissing values:")
print(df.isnull().sum())

print("\nKeladi irrigation distribution:")
print(df["Keladi"].value_counts().sort_index())

print("\nKeladi target percentages:")
print(
    (df["Keladi"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nDate range:")
print(df["Timestamp"].min())
print(df["Timestamp"].max())

print("\nSaved successfully:")
print(OUTPUT_FILE)

print("=====================================")
