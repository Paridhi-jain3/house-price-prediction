import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Page settings
st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

# Read data
data = pd.read_csv("house.csv")

# Train model
X = data[['Size', 'Bedrooms']]
y = data['Price']

model = LinearRegression()
model.fit(X, y)

# Title
st.markdown("<h1 style='text-align:center; color:#4CAF50;'>🏠 House Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Enter house details below</p>", unsafe_allow_html=True)

# Sidebar inputs
st.sidebar.header("House Details")

size = st.sidebar.slider("House Size", 500, 5000, 1500)
bedrooms = st.sidebar.selectbox("Bedrooms", [1,2,3,4,5])

# Prediction
if st.button("🔍 Predict Price"):

    new_house = pd.DataFrame([[size, bedrooms]], columns=['Size', 'Bedrooms'])
    price = model.predict(new_house)

    st.success(f"💰 Estimated Price: ₹ {int(price[0]):,}")

    # Graph
    fig, ax = plt.subplots()

    ax.scatter(data['Size'], data['Price'], label="Old Houses")
    ax.scatter(size, price[0], s=200, marker="x", label="Your House")

    ax.set_xlabel("House Size")
    ax.set_ylabel("Price")
    ax.set_title("House Price Graph")
    ax.legend()

    st.pyplot(fig)

# Dataset
if st.checkbox("Show Dataset"):
    st.write(data)