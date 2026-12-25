
import sys
import numpy as np
import pandas as pd
import sklearn
import matplotlib
import fastapi

print("=" * 45)
print("SAGE ENVIRONMENT VERIFICATION")
print("=" * 45)

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("FastAPI:", fastapi.__version__)

print("\nSAGE BASE ENVIRONMENT READY!")
