import streamlit as st
import pandas as pd
import joblib
import os

# Set page config
st.set_page_config(page_title="SHM Dashboard", page_icon="", layout="centered")

# Load the retrained model
@st.cache_resource
def load_model():
    return joblib.load('model/shm_model_v2.pkl')

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Please run train_model.py first.")
    st.stop()

st.title("AI Structural Health Monitoring")
st.write("Real-time yield prediction using virtual sensor data mapped from SolidWorks FEA.")

# Material Properties (AISI 1020 Steel)
YIELD_STRENGTH = 3.515e8

st.sidebar.header("Testing Control")
st.sidebar.write("Simulate a load to verify against FEA screenshots.")

test_load = st.sidebar.slider("Applied Load (N)", 0, 8000, 1000, step=500)

# Calculate virtual physical sensors
s1 = test_load * 77600 * 0.85
s2 = test_load * 77600 * 0.55
s3 = test_load * 77600 * 0.20

st.sidebar.markdown("### Live Sensor Readings")
st.sidebar.info(f"Sensor 1 (Wall): {s1:.2e} Pa\n\nSensor 2 (Hole): {s2:.2e} Pa\n\nSensor 3 (Mid): {s3:.2e} Pa")

if st.button("Run AI Prediction", type="primary"):
    input_data = pd.DataFrame([[s1, s2, s3]], columns=['Sensor_1_Pa', 'Sensor_2_Pa', 'Sensor_3_Pa'])
    
    pred_stress = model.predict(input_data)[0]
    true_stress = test_load * 77600
    
    st.subheader("Results")
    col1, col2 = st.columns(2)
    col1.metric("AI Predicted Max Stress", f"{pred_stress:,.0f} Pa")
    col2.metric("True SolidWorks Value", f"{true_stress:,.0f} Pa")
    
    accuracy = (1 - abs(pred_stress - true_stress) / true_stress) * 100 if true_stress > 0 else 100
    st.caption(f"**Model Accuracy vs FEA:** {accuracy:.2f}%")
    
    st.markdown("---")
    
    if pred_stress >= YIELD_STRENGTH:
        st.error(f"DANGER: Yield strength ({YIELD_STRENGTH:,.0f} Pa) exceeded. Structural failure likely.")
    elif pred_stress >= (YIELD_STRENGTH * 0.8): 
        st.warning("WARNING: Approaching yield limits. Monitor closely.")
    else:
        st.success("SAFE: Beam is operating within structural limits.")
        
    st.progress(min(pred_stress / YIELD_STRENGTH, 1.0))