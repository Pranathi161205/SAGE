
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "data" / "processed" /
    "irrigation" / "keladi_irrigation_clean.csv"
)

df = pd.read_csv(FILE, parse_dates=["Timestamp"])

print("DATASET VALIDATION")
print("==============================")

print("\nShape:")
print(df.shape)

print("\nColumn information:")
print(df.info())

print("\nStatistical summary:")
print(df[[
    "Soil Moisture 1",
    "Env Temp",
    "Humidity"
]].describe().round(2))

print("\nDuplicate timestamps:")
print(df["Timestamp"].duplicated().sum())

print("\nTimestamp intervals:")
print(df["Timestamp"].diff().value_counts().head(10))

print("\nConsecutive timestamp gaps:")
print(
    (df["Timestamp"].diff() != pd.Timedelta(minutes=1))
    .sum()
)

print("\nTarget distribution:")
print(df["Keladi"].value_counts())

print("\nValidation completed.")
