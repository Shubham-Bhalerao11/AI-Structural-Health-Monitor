import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

print("Generating synthetic FEA data based on SolidWorks parameters...")

# 1. FEA GROUND TRUTH PARAMETERS
# Linear relationship extracted from static simulation: 1 N = 77,600 Pa Max Stress
STRESS_PER_NEWTON = 77600 

# Create 2000 data points up to 8000N to capture the failure threshold
np.random.seed(42)
loads = np.random.uniform(100, 8000, 2000)

# Simulate virtual strain gauges based on spatial stress distributions
s1_ratio = 0.85 # Sensor 1: Fixed Wall edge (High stress)
s2_ratio = 0.55 # Sensor 2: Near through-hole (Concentration zone)
s3_ratio = 0.20 # Sensor 3: Mid-beam (Baseline)

df = pd.DataFrame({
    'Load_N': loads,
    'Sensor_1_Pa': loads * STRESS_PER_NEWTON * s1_ratio,
    'Sensor_2_Pa': loads * STRESS_PER_NEWTON * s2_ratio,
    'Sensor_3_Pa': loads * STRESS_PER_NEWTON * s3_ratio,
    'Actual_Max_Stress_Pa': loads * STRESS_PER_NEWTON
})

# Add 2% Gaussian noise to simulate real-world sensor interference
df['Sensor_1_Pa'] *= np.random.normal(1, 0.02, 2000)
df['Sensor_2_Pa'] *= np.random.normal(1, 0.02, 2000)
df['Sensor_3_Pa'] *= np.random.normal(1, 0.02, 2000)

X = df[['Sensor_1_Pa', 'Sensor_2_Pa', 'Sensor_3_Pa']]
y = df['Actual_Max_Stress_Pa']

# 2. TRAIN THE MODEL
print("Training Random Forest Regressor...")
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. SAVE THE MODEL
# Ensure the model directory exists
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/shm_model_v2.pkl')

print("Model successfully trained and saved to model/shm_model_v2.pkl")