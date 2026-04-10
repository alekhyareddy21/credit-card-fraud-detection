# ============================================================
#  Flask Web App — Credit Card Fraud Detector
# ============================================================

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the saved model
MODEL_PATH = '../models/fraud_model.pkl'
model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully!")
else:
    print("⚠️  Model not found. Train the model first using fraud_detection.py")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = np.array(data['features']).reshape(1, -1)

        if model is None:
            return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]

        result = {
            'prediction': int(prediction),
            'label'     : 'FRAUDULENT 🚨' if prediction == 1 else 'LEGITIMATE ✅',
            'confidence': round(float(probability) * 100, 2)
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model_loaded': model is not None})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
