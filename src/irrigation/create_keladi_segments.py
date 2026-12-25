
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" /
    "irrigation" / "keladi_irrigation_clean.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "processed" /
    "irrigation" / "segments"
)

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=["Timestamp"]
)

# Mark isolated zero readings as suspicious.
# Preserve their original Keladi labels.
df.loc[
    df["Soil Moisture 1"] == 0,
    "Soil Moisture 1"
] = float("nan")

# Fill only isolated missing moisture values
df["Soil Moisture 1"] = df["Soil Moisture 1"].interpolate(
    method="linear",
    limit=1,
    limit_area="inside"
)

# Identify gaps between consecutive timestamps
time_difference = df["Timestamp"].diff()

# Start a new segment after every gap
df["segment_id"] = (
    time_difference != pd.Timedelta(minutes=1)
).cumsum()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save each continuous segment separately
segment_summary = []

for segment_id, segment in df.groupby("segment_id"):

    segment = segment.drop(columns=["segment_id"])

    if len(segment) < 2:
        continue

    filename = OUTPUT_DIR / f"segment_{segment_id:03d}.csv"

    segment.to_csv(filename, index=False)

    segment_summary.append({
        "segment_id": segment_id,
        "records": len(segment),
        "start": segment["Timestamp"].iloc[0],
        "end": segment["Timestamp"].iloc[-1]
    })

summary = pd.DataFrame(segment_summary)

summary.to_csv(
    OUTPUT_DIR / "segment_summary.csv",
    index=False
)

print("SEGMENTATION COMPLETED")
print("==============================")
print("Total segments:", len(summary))
print("Total records:", summary["records"].sum())

print("\nSegment length statistics:")
print(summary["records"].describe())

print("\nLargest segments:")
print(
    summary.nlargest(10, "records").to_string(index=False)
)

print("\nSaved segments to:")
print(OUTPUT_DIR)
