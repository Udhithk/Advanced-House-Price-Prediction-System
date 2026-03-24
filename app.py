import streamlit as st
from src.predict import load_model, predict_price

st.set_page_config(page_title="House Price Predictor")

model = load_model()

st.title("🏠 Advanced House Price Prediction")

st.write("Enter property details:")

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.slider("Bedrooms", 1, 10, 3)
    bathrooms = st.slider("Bathrooms", 1.0, 5.0, 2.0)
    sqft_living = st.slider("Living Area (sqft)", 500, 5000, 1500)
    sqft_lot = st.slider("Lot Size (sqft)", 500, 10000, 3000)
    floors = st.slider("Floors", 1.0, 3.0, 1.0)

with col2:
    waterfront = st.selectbox("Waterfront", [0, 1])
    view = st.selectbox("View Quality (0-4)", [0, 1, 2, 3, 4])
    condition = st.selectbox("Condition (1-5)", [1, 2, 3, 4, 5])
    grade = st.selectbox("Grade (1-13)", list(range(1, 14)))
    yr_built = st.slider("Year Built", 1900, 2024, 2000)

# Feature engineering
house_age = 2024 - yr_built

if st.button("Predict Price"):
    features = [bedrooms, bathrooms, sqft_living, sqft_lot, floors,
                waterfront, view, condition, grade, yr_built, house_age]

    price = predict_price(model, features)

    st.success(f"💰 Estimated Price: ${int(price):,}")