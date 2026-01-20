# Wine Cultivar Origin Prediction - Model Development
# Algorithm: Random Forest Classifier

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# 1. Load the Wine Dataset
print("Loading Wine Dataset...")
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df['cultivar'] = wine.target

print(f"Dataset shape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nDataset Info:")
print(df.info())
print(f"\nCultivar distribution:\n{df['cultivar'].value_counts()}")

# 2. Data Preprocessing

# Check for missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Feature Selection - Select 6 features
# Selected features: alcohol, malic_acid, flavanoids, color_intensity, hue, proline
selected_features = [
    'alcohol',
    'malic_acid', 
    'flavanoids',
    'color_intensity',
    'hue',
    'proline'
]

X = df[selected_features]
y = df['cultivar']

print(f"\nSelected Features: {selected_features}")
print(f"Feature matrix shape: {X.shape}")

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Feature Scaling (Mandatory)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed using StandardScaler")

# 3. Model Training - Random Forest Classifier
print("\n" + "="*60)
print("Training Random Forest Classifier...")
print("="*60)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)
print("Model training completed!")

# 4. Model Evaluation
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Training Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")

# Test Accuracy
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Classification Report
print("\n" + "-"*60)
print("CLASSIFICATION REPORT (Test Set)")
print("-"*60)
print(classification_report(
    y_test, 
    y_test_pred, 
    target_names=wine.target_names,
    digits=4
))

# Confusion Matrix
print("\n" + "-"*60)
print("CONFUSION MATRIX (Test Set)")
print("-"*60)
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print("\nClass Labels:", wine.target_names)

# Feature Importance
print("\n" + "-"*60)
print("FEATURE IMPORTANCE")
print("-"*60)
feature_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)
print(feature_importance)

# 5. Save Model and Scaler
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

# Save using Joblib
joblib.dump(model, 'model/wine_cultivar_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(selected_features, 'model/selected_features.pkl')

print("✓ Model saved to: model/wine_cultivar_model.pkl")
print("✓ Scaler saved to: model/scaler.pkl")
print("✓ Selected features saved to: model/selected_features.pkl")

# Test loading the model
print("\nTesting model loading...")
loaded_model = joblib.load('model/wine_cultivar_model.pkl')
loaded_scaler = joblib.load('model/scaler.pkl')
print("✓ Model and scaler loaded successfully!")

# Make a sample prediction
sample_data = X_test.iloc[0:1]
sample_scaled = loaded_scaler.transform(sample_data)
prediction = loaded_model.predict(sample_scaled)
print(f"\nSample Prediction Test:")
print(f"Input features: {sample_data.values[0]}")
print(f"Predicted Cultivar: {prediction[0]} ({wine.target_names[prediction[0]]})")
print(f"Actual Cultivar: {y_test.iloc[0]} ({wine.target_names[y_test.iloc[0]]})")

print("\n" + "="*60)
print("MODEL DEVELOPMENT COMPLETED SUCCESSFULLY!")
print("="*60)