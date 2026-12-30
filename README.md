
# SAGE – Smart Agriculture System

## Project Modules

### Module 1: Soil Fertility Prediction
RFTransformer – Random Forest + Tabular Transformer.

Input:
N, P, K, pH, S, Zn, Fe, Cu

Output:
Low / Medium / High Soil Fertility

### Module 2: Intelligent Irrigation
- Sensor Fault Detection
- Sensor Data Correction
- GRU-based Irrigation Prediction
- Automated Irrigation

## Technologies
- Python
- Scikit-learn
- PyTorch (Google Colab)
- FastAPI
- ESP32
- Blynk IoT
- Multilingual Voice Assistant


## Irrigation Prediction – GRU Model

### Dataset
- Dataset: Potted Plant Irrigation Dataset
- Plant used: Keladi
- Dataset type: Semi-synthetic
- Input features:
  - Soil Moisture
  - Environmental Temperature
  - Humidity
- Sequence length: 30 minutes

### GRU Architecture
- GRU: 64 units
- Dropout: 0.2
- Dense: 32 neurons
- Output: Sigmoid (Irrigation ON/OFF)
- Total parameters: 15,361

### Initial Test Results
- Accuracy: 89.52%
- Precision: 57.39%
- Recall: 28.98%
- F1 Score: 38.51%
- Average Precision: 46.65%
- Decision threshold: 0.7565761

Note: The threshold was selected using validation data.
The dataset is semi-synthetic, and real-world tomato-pot
validation is still required.

### Model Artifacts
- Trained model: `models/irrigation/keladi_gru_best.keras`
- Scaler: `models/irrigation/gru_feature_scaler.pkl`
- Threshold: `models/irrigation/keladi_gru_threshold.json`
- Evaluation: `reports/irrigation/keladi_gru_evaluation.json`
