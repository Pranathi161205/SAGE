
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "data" / "raw" /
    "IoT-based Smart Irrigation Dataset" /
    "potted_plant_irrigation.xlsx"
)

notes = pd.read_excel(
    FILE,
    sheet_name="Notes",
    header=None
)

keywords = [
    "Keladi",
    "Jasmine",
    "Best Time",
    "irrigation",
    "pump",
    "relay",
    "water",
    "litre",
    "liter",
    "target",
    "label"
]

for index, row in notes.iterrows():
    values = [
        str(v) for v in row.tolist()
        if pd.notna(v)
    ]

    combined = " | ".join(values)

    if any(word.lower() in combined.lower() for word in keywords):
        print(f"\nROW {index + 1}:")
        print(combined)
