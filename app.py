
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from pathlib import Path
from PIL import Image

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Plant Disease Detection System")
st.write(
    "Upload a plant leaf image to identify possible diseases "
    "using Deep Learning and MobileNetV2."
)

# --------------------------------
# 2. FILE PATHS
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "plant_disease_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
DISEASE_PATH = BASE_DIR / "disease_info.json"

# --------------------------------
# 3. LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    if MODEL_PATH.stat().st_size < 1000:
        raise ValueError(
            "Model file is too small. Check whether the correct "
            "model was uploaded to GitHub."
        )

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False,
        safe_mode=False
    )

# --------------------------------
# 4. LOAD CLASS NAMES
# --------------------------------

@st.cache_data
def load_class_names():
    if not CLASS_PATH.exists():
        raise FileNotFoundError("class_names.json not found.")

    with open(CLASS_PATH, "r") as file:
        return json.load(file)

# --------------------------------
# 5. LOAD DISEASE INFORMATION
# --------------------------------

@st.cache_data
def load_disease_info():
    if not DISEASE_PATH.exists():
        return {}

    with open(DISEASE_PATH, "r") as file:
        return json.load(file)

# --------------------------------
# 6. PREPARE IMAGE
# --------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Match the 0-1 normalization used during training
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array

# --------------------------------
# 7. GET DISEASE INFORMATION
# --------------------------------

def get_disease_details(disease_name, disease_info):

    details = disease_info.get(disease_name, {})

    if not isinstance(details, dict):
        details = {}

    if not details:
        return (
            "Information is not available for this class.",
            "Please consult an agricultural expert for advice."
        )

    description = (
        details.get("description")
        or details.get("cause")
        or "No description available."
    )

    recommendation = (
        details.get("recommendation")
        or details.get("treatment")
        or details.get("prevention")
        or "Consult an agricultural expert for treatment advice."
    )

    return description, recommendation

# --------------------------------
# 8. MAIN APPLICATION
# --------------------------------

try:
    model = load_model()
    class_names = load_class_names()
    disease_info = load_disease_info()

    st.success("MobileNetV2 model loaded successfully!")

except Exception as e:
    st.error("Unable to load the project files.")
    st.exception(e)
    st.stop()

# --------------------------------
# 9. IMAGE UPLOAD
# --------------------------------

st.subheader("Upload Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Plant Leaf",
            use_container_width=True
        )

    with col2:

        st.subheader("Disease Prediction")

        if st.button("Predict Disease", type="primary"):

            try:
                input_array = preprocess_image(image)

                predictions = model.predict(
                    input_array,
                    verbose=0
                )

                predicted_index = int(
                    np.argmax(predictions[0])
                )

                confidence = float(
                    predictions[0][predicted_index]
                )

                if predicted_index >= len(class_names):
                    raise ValueError(
                        "Prediction index does not match class names."
                    )

                predicted_class = class_names[predicted_index]

                st.success("Prediction completed!")

                st.markdown("### 🌱 Predicted Disease")
                st.write(f"**{predicted_class}**")

                st.markdown("### 📊 Confidence Score")

                st.progress(
                    min(max(confidence, 0.0), 1.0)
                )

                st.write(
                    f"{confidence * 100:.2f}%"
                )

                # Disease information
                description, recommendation = get_disease_details(
                    predicted_class,
                    disease_info
                )

                st.markdown("### 🔍 Disease Information")
                st.write(description)

                st.markdown("### 💊 Recommendation")
                st.write(recommendation)

                # Top 3 predictions
                st.markdown("### Top 3 Predictions")

                top_indices = np.argsort(
                    predictions[0]
                )[-3:][::-1]

                for index in top_indices:
                    st.write(
                        f"**{class_names[index]}:** "
                        f"{predictions[0][index] * 100:.2f}%"
                    )

                st.caption(
                    "Predictions are model estimates, not a "
                    "confirmed agricultural diagnosis."
                )

            except Exception as e:
                st.error("Error during prediction.")
                st.exception(e)

else:
    st.info("Please upload a plant leaf image to get started.")

# --------------------------------
# 10. FOOTER
# --------------------------------

st.divider()

st.markdown(
    "Developed using Python, TensorFlow, "
    "MobileNetV2 and Streamlit."
)

st.caption("Plant Disease Detection Using Deep Learning")
