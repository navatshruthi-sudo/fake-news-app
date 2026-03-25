import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

# -------------------------------
# Load Data
# -------------------------------
@st.cache_data
def load_data():
    data = pd.read_csv("news.csv")
    return data

data = load_data()

# -------------------------------
# Title
# -------------------------------
st.title("📰 Fake News Detection App")

st.write("Check whether the news is REAL or FAKE using Machine Learning")

# -------------------------------
# Show Dataset
# -------------------------------
st.subheader("📊 Dataset Preview")
st.dataframe(data)

st.subheader("📋 Static Table View")
st.table(data.head())

# -------------------------------
# Dataset Info
# -------------------------------
st.subheader("📌 Dataset Information")
st.write("Shape:", data.shape)
st.write("Columns:", data.columns)

# Metrics
st.subheader("📈 Dataset Metrics")
st.metric("Total Rows", data.shape[0])
st.metric("Total Columns", data.shape[1])

# -------------------------------
# Prepare Model
# -------------------------------
X = data['text']
y = data['label']

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_vectorized = vectorizer.fit_transform(X)

model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_vectorized, y)

# -------------------------------
# User Input
# -------------------------------
st.subheader("📝 Enter News Text")

user_input = st.text_area("Enter the news here...")

st.text("Click the button to predict")

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)

        # Confidence score
        score = model.decision_function(input_vector)
        confidence = round(abs(score[0]) * 100 / 2, 2)

        st.subheader("Prediction Result")

        # Show label
        if prediction[0] == "FAKE":
            st.error("🚨 FAKE NEWS")
        else:
            st.success("✅ REAL NEWS")

        # Progress bar
        st.progress(int(min(confidence, 100)))

        # Show percentage
        st.write(f"Confidence: {confidence}%")

        # Feedback buttons
        st.write("Give feedback:")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("👍 Real"):
                st.success("Thanks for feedback!")

        with col2:
            if st.button("👎 Fake"):
                st.warning("Thanks for feedback!")