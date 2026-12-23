
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import cv2
from PIL import Image

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Plant Disease Detection System")
st.write("Upload a plant leaf image to predict its disease.")

MODEL_PATH = "models/plant_disease_resnet50_finetuned.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

with open("class_names.json", "r") as f:
    class_names = json.load(f)

with open("disease_info.json", "r") as f:
    disease_info = json.load(f)

uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    if st.button("Predict Disease"):
        resized_image = image.resize((224, 224))
        image_array = np.array(resized_image).astype("float32") / 255.0
        input_image = np.expand_dims(image_array, axis=0)

        predictions = model.predict(input_image)
        predicted_index = int(np.argmax(predictions[0]))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[0][predicted_index]) * 100

        st.subheader("Prediction Result")
        st.success(f"Predicted Class: {predicted_class}")
        st.metric("Confidence", f"{confidence:.2f}%")

        info = disease_info.get(predicted_class, {})

        st.subheader("Disease Information")
        st.write("**Disease:**", info.get("disease", predicted_class))
        st.write("**Possible Cause:**", info.get("cause", "Information unavailable"))
        st.write(
            "**General Recommendation:**",
            info.get("recommendation", "Consult an agricultural expert.")
        )

        st.info(
            "This is an AI-generated prediction, not a confirmed diagnosis. "
            "Consult an agricultural expert before taking treatment decisions."
        )
