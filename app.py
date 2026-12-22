"""Upload a chest X-ray and see the prediction. Start it with: streamlit run app.py"""
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.title("Pneumonia Detection")
st.caption("A student project for learning. Not for medical use.")


@st.cache_resource
def get_model():
    return load_model("pneumonia_model.h5")


file = st.file_uploader("Choose a chest X-ray", type=["jpg", "jpeg", "png"])
from pathlib import Path

if not Path("pneumonia_model.h5").is_file():
    st.info("Model weights are not included. Place the trained pneumonia_model.h5 in the project folder to enable the classroom demo.")
    st.stop()

if file:
    xray = Image.open(file).convert("RGB")
    st.image(xray, width=350)

    # The same preprocessing as training: 224 x 224 pixels, values from 0 to 1
    pixels = np.array(xray.resize((224, 224)), dtype="float32") / 255
    chance = float(get_model().predict(pixels[None])[0][0])

    st.subheader("Pneumonia" if chance > 0.5 else "Normal")
    st.write(f"Model output score: {chance:.3f}. This is not a clinical probability.")
