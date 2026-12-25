
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "data" / "processed" /
    "irrigation" / "keladi_irrigation_clean.csv"
)

df = pd.read_csv(FILE, parse_dates=["Timestamp"])

moisture = df["Soil Moisture 1"]

print("SOIL MOISTURE DIAGNOSTICS")
print("==============================")

print("\nExact zero readings:", (moisture == 0).sum())
print("Readings below 10:", (moisture < 10).sum())
print("Readings above 65:", (moisture > 65).sum())
print("Readings equal to 100:", (moisture == 100).sum())

print("\nLowest 15 readings:")
print(moisture.nsmallest(15).to_list())

print("\nHighest 15 readings:")
print(moisture.nlargest(15).to_list())

# Consecutive zero readings
zero = moisture.eq(0)
groups = (~zero).cumsum()

zero_runs = (
    df.loc[zero]
    .groupby(groups[zero])
    .size()
)

print("\nNumber of consecutive zero-reading groups:")
print(len(zero_runs))

print("\nLongest consecutive zero-reading run:")
print(zero_runs.max() if not zero_runs.empty else 0)

print("\nZero-reading timestamps:")
print(df.loc[zero, ["Timestamp", "Soil Moisture 1", "Keladi"]].head(20))

print("\nDiagnostic completed.")
