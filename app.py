"""
Wine Cultivar Origin Prediction System - Flask Web Application
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model, scaler, and feature names
try:
    model = joblib.load('model/wine_cultivar_model.pkl')
    scaler = joblib.load('model/scaler.pkl')
    selected_features = joblib.load('model/selected_features.pkl')
    print("✓ Model, scaler, and features loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    scaler = None
    selected_features = None

# Cultivar names mapping
CULTIVAR_NAMES = {
    0: "Class 0",
    1: "Class 1",
    2: "Class 2"
}

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html', features=selected_features)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded. Please ensure model files exist.'
            }), 500
        
        # Get input data from form
        features = []
        for feature_name in selected_features:
            value = request.form.get(feature_name)
            if value is None or value == '':
                return jsonify({
                    'error': f'Missing value for {feature_name}'
                }), 400
            features.append(float(value))
        
        # Convert to numpy array and reshape
        input_data = np.array(features).reshape(1, -1)
        
        # Scale the input data
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        prediction_proba = model.predict_proba(input_scaled)[0]
        
        # Get cultivar name
        cultivar_name = CULTIVAR_NAMES.get(prediction, f"Cultivar {prediction}")
        
        # Prepare response
        response = {
            'prediction': int(prediction),
            'cultivar_name': cultivar_name,
            'confidence': float(prediction_proba[prediction]) * 100,
            'probabilities': {
                CULTIVAR_NAMES[i]: float(prob) * 100 
                for i, prob in enumerate(prediction_proba)
            }
        }
        
        return jsonify(response)
    
    except ValueError as e:
        return jsonify({'error': f'Invalid input: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })

if __name__ == '__main__':
    # Use environment variable for port (required for deployment)
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)