
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "data" / "processed" /
    "irrigation" / "segments" /
    "segment_summary.csv"
)

df = pd.read_csv(FILE)

lengths = df["records"]

print("SEGMENT LENGTH ANALYSIS")
print("==============================")

for window in [15, 30, 45, 60, 90, 120]:
    eligible = lengths[lengths >= window]

    # Number of overlapping windows possible
    total_sequences = (
        eligible - window + 1
    ).sum()

    print(f"\nWindow length: {window} minutes")
    print("Eligible segments:", len(eligible))
    print("Possible sequences:", int(total_sequences))

print("\nSegment length distribution:")
print(lengths.describe().round(2))

print("\nAnalysis completed.")
