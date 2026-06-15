import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("Bengaluru_House_Data.csv")

# Load model files
model = pickle.load(open("house_price_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# Location list
locations = [c.replace("location_", "") for c in columns if c.startswith("location_")]


# Header


st.title("🏠 Bengaluru House Price Prediction")

st.write("### AIML Mini Project")
st.write("Student Name : SIVA VIGNESH T")
st.write("SRN : PES1PG25CA216")


# Dataset Information


st.subheader("📊 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Rows", df.shape[0])

with col2:
    st.metric("Total Columns", df.shape[1])

# Dataset Preview

st.subheader("📄 Dataset Preview")

st.dataframe(df.head())


# Prediction Section


st.subheader("🏡 Predict House Price")

sqft = st.number_input(
    "Total Sqft",
    min_value=500
)

bath = st.number_input(
    "Bathrooms",
    min_value=1
)

balcony = st.number_input(
    "Balcony",
    min_value=0
)

bhk = st.number_input(
    "BHK",
    min_value=1
)

location = st.selectbox(
    "Location",
    locations
)


# Prediction


if st.button("Predict Price"):

    data = pd.DataFrame(
        np.zeros((1, len(columns))),
        columns=columns
    )

    data["total_sqft"] = sqft
    data["bath"] = bath
    data["balcony"] = balcony
    data["bhk"] = bhk

    loc_col = "location_" + location

    if loc_col in data.columns:
        data[loc_col] = 1

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    st.success(
        f"Predicted House Price: ₹ {prediction[0]:.2f} Lakhs"
    )