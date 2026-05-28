import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

# Page settings
st.set_page_config(
    page_title="Weather Prediction",
    page_icon="🌦️",
    layout="centered"
)

# Title
st.title("🌦️ Weather Data Analysis & Prediction")

st.write("This project predicts passenger trends using Linear Regression.")

# Load dataset
df = pd.read_csv("weather.csv")

# Convert month names into numbers
months = {
    "January":1,
    "February":2,
    "March":3,
    "April":4,
    "May":5,
    "June":6,
    "July":7,
    "August":8,
    "September":9,
    "October":10,
    "November":11,
    "December":12
}

df["month_num"] = df["month"].map(months)

# Features and target
X = df[["month_num"]]
y = df["passengers"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Slider input
month_input = st.slider(
    "Select Month Number",
    1,
    12
)

# Prediction
prediction = model.predict([[month_input]])

st.subheader(f"Predicted Passenger Value: {prediction[0]:.2f}")

# Graph
st.subheader("Passenger Trend Graph")

fig, ax = plt.subplots()

ax.plot(
    df["month_num"],
    df["passengers"]
)

ax.set_xlabel("Month Number")
ax.set_ylabel("Passengers")

st.pyplot(fig)

# Show dataset
if st.checkbox("Show Dataset"):
    st.write(df)