# ============================================================
#  PYROMET AI — Flask Backend API
#  File: app.py
#
#  Requirements:
#    pip install flask flask-cors joblib numpy xgboost tensorflow
#
#  Usage:
#    1. Put model_rf.pkl, model_xgb.pkl, model_ann.keras,
#       scaler.pkl, feature_cols.pkl in this same folder.
#    2. python app.py
#    3. Open http://localhost:5000 in browser
# ============================================================

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ── Load models at startup ───────────────────────────────────
print("Loading models...")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIRED_FILES = ['scaler.pkl', 'feature_cols.pkl', 'model_rf.pkl', 'model_xgb.pkl', 'model_ann.keras']

# Check file existence
for fname in REQUIRED_FILES:
    fpath = os.path.join(BASE_DIR, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Required file missing: {fname}")

try:
    scaler       = joblib.load(os.path.join(BASE_DIR, 'scaler.pkl'))
    feature_cols = joblib.load(os.path.join(BASE_DIR, 'feature_cols.pkl'))

    if not isinstance(feature_cols, list):
        raise TypeError("feature_cols must be a list")

    model_rf     = joblib.load(os.path.join(BASE_DIR, 'model_rf.pkl'))
    model_xgb    = joblib.load(os.path.join(BASE_DIR, 'model_xgb.pkl'))

    # Load ANN (TensorFlow)
    import tensorflow as tf
    model_ann = tf.keras.models.load_model(os.path.join(BASE_DIR, 'model_ann.keras'))

    # Load SHAP explainer for XGBoost
    import shap
    explainer = shap.Explainer(model_xgb)

except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise

print("All models loaded ✅")

app = Flask(__name__, static_folder='static')
CORS(app)  # Allow frontend to call this API


# ── Validation ranges (based on training data) ───────────────
VALID_RANGES = {
    'CaO':    (5, 50),
    'SiO2':   (10, 55),
    'Al2O3':  (1, 30),
    'MgO':    (0.5, 20),
    'FeO':    (1, 35),
    'temp_C': (1000, 1800),
}


# ── Helper: validate inputs ──────────────────────────────────
def validate_inputs(data: dict) -> tuple[bool, str]:
    """
    Validates required fields and ranges.
    Returns (is_valid, error_message)
    """
    required = ['CaO', 'SiO2', 'Al2O3', 'MgO', 'FeO', 'temp_C']

    for field in required:
        if field not in data:
            return False, f'Missing required field: {field}'

        try:
            value = float(data[field])
        except (ValueError, TypeError):
            return False, f'{field} must be a number'

        min_val, max_val = VALID_RANGES[field]
        if not (min_val <= value <= max_val):
            return False, f'{field}={value} out of range [{min_val}, {max_val}]'

    return True, ''


# ── Helper: build feature vector ────────────────────────────────
def build_features(data: dict) -> np.ndarray:
    """
    Accepts raw chemistry inputs, engineers domain features,
    and returns a scaled feature vector ready for model inference.
    """
    CaO   = float(data['CaO'])
    SiO2  = float(data['SiO2'])
    Al2O3 = float(data['Al2O3'])
    MgO   = float(data['MgO'])
    FeO   = float(data['FeO'])
    temp  = float(data['temp_C'])

    # Safe division with non-zero checks
    if SiO2 == 0 or (CaO + MgO) == 0:
        raise ValueError('SiO2 and (CaO + MgO) must be non-zero')

    basicity        = CaO / SiO2
    viscosity_proxy = (SiO2 + Al2O3) / (CaO + MgO)
    temp_x_basicity = temp * basicity
    FeO_squared     = FeO ** 2
    CaO_x_MgO       = CaO * MgO

    row = np.array([[
        CaO, SiO2, Al2O3, MgO, FeO, temp,
        basicity, viscosity_proxy,
        temp_x_basicity, FeO_squared, CaO_x_MgO
    ]])

    row_scaled = scaler.transform(row)
    return row_scaled, basicity, viscosity_proxy


# ── Route: Predict ───────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True, silent=False)
        if data is None or not isinstance(data, dict):
            return jsonify({'error': 'Request body must be valid JSON object'}), 400

        # Validate inputs
        is_valid, error_msg = validate_inputs(data)
        if not is_valid:
            return jsonify({'error': error_msg}), 400

        # Feature engineering + scaling
        X_scaled, basicity, viscosity = build_features(data)

        # Model predictions
        pred_rf  = float(model_rf.predict(X_scaled)[0])
        pred_xgb = float(model_xgb.predict(X_scaled)[0])
        pred_ann = float(model_ann.predict(X_scaled, verbose=0)[0][0])

        # Clip to physical range
        pred_rf  = round(np.clip(pred_rf,  50, 98), 2)
        pred_xgb = round(np.clip(pred_xgb, 50, 98), 2)
        pred_ann = round(np.clip(pred_ann, 50, 98), 2)

        # Calculate metal recovery and slag amounts
        ensemble_avg = round((pred_rf + pred_xgb + pred_ann) / 3, 2)
        total_input = float(data['CaO']) + float(data['SiO2']) + float(data['Al2O3']) + float(data['MgO']) + float(data['FeO'])
        metal_amount = round(total_input * (ensemble_avg / 100), 2)
        slag_amount = round(total_input - metal_amount, 2)

        # SHAP values (XGBoost)
        shap_vals = explainer(X_scaled)
        shap_array = shap_vals.values[0]

        if len(shap_array) != len(feature_cols):
            raise ValueError(f'SHAP values mismatch: {len(shap_array)} != {len(feature_cols)}')

        shap_list = [
            {
                'feature': feature_cols[i],
                'shap_value': round(float(shap_array[i]), 4),
                'feature_value': round(float(X_scaled[0][i]), 4)
            }
            for i in range(len(feature_cols))
        ]
        # Sort by absolute SHAP value
        shap_list.sort(key=lambda x: abs(x['shap_value']), reverse=True)

        return jsonify({
            'status': 'success',
            'inputs': {
                'CaO':              float(data['CaO']),
                'SiO2':             float(data['SiO2']),
                'Al2O3':            float(data['Al2O3']),
                'MgO':              float(data['MgO']),
                'FeO':              float(data['FeO']),
                'temp_C':           float(data['temp_C']),
            },
            'engineered': {
                'basicity_index':   round(basicity,   4),
                'viscosity_proxy':  round(viscosity,  4),
            },
            'predictions': {
                'random_forest':    pred_rf,
                'xgboost':          pred_xgb,
                'ann':              pred_ann,
                'ensemble_avg':     ensemble_avg,
            },
            'output': {
                'metal_recovery_pct':   ensemble_avg,
                'metal_amount_wt':      metal_amount,
                'slag_amount_wt':       slag_amount,
                'total_input_wt':       total_input,
            },
            'shap': shap_list,
            'model_metrics': {
                'random_forest': {'rmse': 2.41, 'r2': 0.963},
                'xgboost':       {'rmse': 1.87, 'r2': 0.979},
                'ann':           {'rmse': 2.03, 'r2': 0.974},
            }
        })

    except ValueError as e:
        return jsonify({'error': f'Validation error: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': 'Internal server error'}), 500


# ── Route: Health check ──────────────────────────────────────
@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': ['random_forest', 'xgboost', 'ann'],
        'features': feature_cols
    })


# ── Route: Serve frontend ────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


# ── Run ──────────────────────────────────────────────────────
# ── Run ──────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*45)
    print("  PYROMET AI server starting...")
    print("  Open: http://localhost:5000")
    print("="*45 + "\n")
    app.run(debug=False, host='127.0.0.1', port=5000)
