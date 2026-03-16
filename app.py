import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

MODEL_PATH = "models/skin_model.h5"
IMG_SIZE = 224

model = load_model(MODEL_PATH)

class_names = [
    "Actinic Keratoses",
    "Basal Cell Carcinoma",
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanocytic Nevi",
    "Melanoma",
    "Vascular Lesions"
]

st.title("Skin Disease Classification")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def preprocess_image(image):
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    image = np.reshape(image, (1, IMG_SIZE, IMG_SIZE, 3))
    return image

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(image, caption="Uploaded Image", width=300)

    processed_image = preprocess_image(image)
    prediction = model.predict(processed_image)

    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    disease_name = class_names[predicted_class]

    st.subheader(f"Prediction: {disease_name}")
    st.write(f"Confidence: {confidence:.2f}%")