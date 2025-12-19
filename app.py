import streamlit as st
import pickle
import numpy as np

# Load the trained model
MODEL_PATH = "adult11.pkl"

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

st.set_page_config(page_title="ML Model Deployment", layout="centered")

st.title("🔮 Machine Learning Model Prediction App")
st.write("Enter input values to get the prediction")

# Detect number of features required by the model
try:
    n_features = model.n_features_in_
except AttributeError:
    st.error("Model does not expose n_features_in_. Please check the model.")
    st.stop()

st.subheader("📥 Input Features")

inputs = []
for i in range(n_features):
    value = st.number_input(f"Feature {i+1}", value=0.0)
    inputs.append(value)

input_array = np.array(inputs).reshape(1, -1)

if st.button("🚀 Predict"):
    try:
        prediction = model.predict(input_array)
        st.success(f"✅ Prediction Result: **{prediction[0]}**")
    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")
