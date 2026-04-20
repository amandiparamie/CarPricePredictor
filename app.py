import streamlit as st
import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load model and preprocessors
model = joblib.load("best_model_price_predictor.pkl")
scaler = joblib.load("scaler.pkl")      
encoders = joblib.load("label_encoders.pkl")

# Load raw data and drop missing values
df = pd.read_csv("used_car_data/used_car_price_dataset_extended.csv").dropna()

st.title("Used Car Price Predictor Dashboard")

# Data Summary
st.subheader("Dataset Overview")
st.write("Dataset shape:", df.shape)
st.dataframe(df.head())

# Visualization
st.subheader("Price Distribution")
fig1, ax1 = plt.subplots()
sns.histplot(df['price_usd'], kde=True, ax=ax1)
st.pyplot(fig1)

# Input Form
st.subheader("Enter Car Details for Prediction")

make_year = st.slider("Make Year", 1995, 2023, 2015)
mileage_kmpl = st.number_input("Mileage (km/l)", min_value=5.0, max_value=50.0, value=15.0)
engine_cc = st.number_input("Engine Size (cc)", min_value=600, max_value=5000, value=1500)
fuel_type = st.selectbox("Fuel Type", df['fuel_type'].unique())
owner_count = st.selectbox("Number of Owners", sorted(df['owner_count'].unique()))
brand = st.selectbox("Brand", df['brand'].unique())
transmission = st.selectbox("Transmission", df['transmission'].unique())
color = st.selectbox("Color", df['color'].unique())
service_history = st.selectbox("Service History", df['service_history'].unique())
accidents_reported = st.selectbox("Accidents Reported", sorted(df['accidents_reported'].unique()))
insurance_valid = st.selectbox("Insurance Valid", df['insurance_valid'].unique())

# Create sample input dataframe
input_data = pd.DataFrame({
    'make_year': [make_year],
    'mileage_kmpl': [mileage_kmpl],
    'engine_cc': [engine_cc],
    'fuel_type': [fuel_type],
    'owner_count': [owner_count],
    'brand': [brand],
    'transmission': [transmission],
    'color': [color],
    'service_history': [service_history],
    'accidents_reported': [accidents_reported],
    'insurance_valid': [insurance_valid]
})

# Apply label encoding
for col in input_data.select_dtypes(include='object').columns:
    le = encoders[col]
    input_data[col] = le.transform(input_data[col])

# Scale all features
input_scaled = scaler.transform(input_data)

# Predict using the scaled data
if st.button("Predict Price (USD)"):
    prediction = model.predict(input_scaled)[0]
    st.success(f"💰 Estimated Price: ${round(prediction, 2)}")