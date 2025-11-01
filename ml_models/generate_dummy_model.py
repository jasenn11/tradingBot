import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs(os.path.dirname(__file__), exist_ok=True)

# Create dummy dataset
X = np.random.randn(100, 5)
y = np.random.randint(0, 2, 100)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(X_scaled, y)

# Save model and scaler to ml_models folder
model_path = os.path.join(os.path.dirname(__file__), 'rf_model.joblib')
scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.joblib')
joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print('Dummy model and scaler saved:', model_path, scaler_path)
