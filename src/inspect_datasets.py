
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

print("=" * 65)
print("SAGE DATASET INSPECTION")
print("=" * 65)

# Inspect all CSV files without loading them completely
for file in sorted(RAW_DIR.rglob("*.csv")):

    print("\n" + "-" * 65)
    print("FILE:", file.relative_to(BASE_DIR))
    print("SIZE:", round(file.stat().st_size / (1024 * 1024), 2), "MB")

    try:
        df = pd.read_csv(file, nrows=5)

        print("COLUMNS:")
        print(list(df.columns))

        print("\nSAMPLE DATA:")
        print(df.head(3).to_string(index=False))

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 65)
print("DATASET INSPECTION COMPLETED")
print("=" * 65)
