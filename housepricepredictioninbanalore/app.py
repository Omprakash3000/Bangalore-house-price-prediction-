import streamlit as st
import pandas as pd
import joblib

st.title("🏙 Bangalore House Price Prediction")

# Try loading model safely
try:
    model = joblib.load("bangalore_house_price_model.pkl")
except:
    st.error("Model file not found! Please run train_bangalore_model.py first.")
    st.stop()

st.write("Enter property details below.")

area_type = st.selectbox(
    "Area Type",
    ["Super built-up Area", "Plot Area", "Built-up Area"]
)

location = st.selectbox(
    "Location",
    [
        "Whitefield", "Electronic City", "Indiranagar", "Koramangala",
        "Marathahalli", "HSR Layout", "JP Nagar", "Yelahanka",
        "Rajajinagar", "Hebbal"
    ]
)

total_sqft = st.number_input("Total Square Feet", 500, 5000, 1200)
bath = st.number_input("Bathrooms", 1, 10, 2)
balcony = st.number_input("Balconies", 0, 5, 1)
bhk = st.number_input("BHK", 1, 10, 2)

if st.button("Predict Price 💰"):

    input_data = pd.DataFrame({
        "area_type": [area_type],
        "location": [location],
        "total_sqft": [total_sqft],
        "bath": [bath],
        "balcony": [balcony],
        "bhk": [bhk]
    })

    prediction = model.predict(input_data)

    st.success(f"Estimated Price: ₹ {int(prediction[0]):,}")


# import joblib
# import os

# model_path = "bangalore_house_price_model.pkl"

# if not os.path.exists(model_path):
#     st.error("Model file not found! Please run train_bangalore_model.py first.")
# else:
#     model = joblib.load(model_path)
