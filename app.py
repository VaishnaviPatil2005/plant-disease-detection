
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from PIL import Image

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Plant Disease Detection System")
st.write(
    "An AI-powered application that detects plant diseases "
    "using Deep Learning and MobileNetV2."
)

st.divider()

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "plant_disease_mobilenetv2.keras"

CLASS_PATH = BASE_DIR / "class_names.json"
DISEASE_PATH = BASE_DIR / "disease_info.json"

# Search possible model locations
possible_paths = [
    BASE_DIR / "models" / MODEL_NAME,
    BASE_DIR / MODEL_NAME
]

MODEL_PATH = None

for path in possible_paths:
    if path.is_file():
        MODEL_PATH = path
        break

# Search inside other repository folders
if MODEL_PATH is None:
    matches = list(BASE_DIR.rglob(MODEL_NAME))
    if matches:
        MODEL_PATH = matches[0]

# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model(model_path):

    return tf.keras.models.load_model(
        str(model_path),
        compile=False,
        safe_mode=False
    )


# ==========================================
# 4. LOAD CLASS NAMES
# ==========================================

@st.cache_data
def load_class_names():

    if not CLASS_PATH.is_file():
        raise FileNotFoundError(
            "class_names.json is missing from GitHub."
        )

    with open(CLASS_PATH, "r") as file:
        names = json.load(file)

    if not isinstance(names, list) or len(names) == 0:
        raise ValueError(
            "class_names.json must contain a list of class names."
        )

    return names


# ==========================================
# 5. LOAD DISEASE INFORMATION
# ==========================================

@st.cache_data
def load_disease_info():

    if not DISEASE_PATH.is_file():
        st.warning(
            "disease_info.json not found. "
            "General recommendations will be displayed."
        )
        return {}

    with open(DISEASE_PATH, "r") as file:
        return json.load(file)


# ==========================================
# 6. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Same normalization used during training
    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# 7. DISEASE INFORMATION
# ==========================================

def get_disease_details(
    disease_name,
    disease_info
):

    details = disease_info.get(disease_name, {})

    if not isinstance(details, dict):
        details = {}

    description = (
        details.get("description")
        or details.get("cause")
        or "Detailed disease description is unavailable."
    )

    recommendation = (
        details.get("recommendation")
        or details.get("treatment")
        or details.get("prevention")
        or "Consult an agricultural expert for appropriate treatment."
    )

    return description, recommendation


# ==========================================
# 8. CHECK AND LOAD PROJECT FILES
# ==========================================

if MODEL_PATH is None:

    st.error("MobileNetV2 model file was not found.")

    st.write("Expected model filename:")
    st.code(MODEL_NAME)

    st.write("Expected locations:")
    st.code(
        "models/plant_disease_mobilenetv2.keras\n"
        "plant_disease_mobilenetv2.keras"
    )

    st.write("Files currently available in your repository:")

    available_files = [
        str(p.relative_to(BASE_DIR))
        for p in BASE_DIR.rglob("*")
        if p.is_file()
    ]

    st.code("\n".join(available_files))

    st.stop()


try:

    model = load_model(str(MODEL_PATH))

    class_names = load_class_names()

    disease_info = load_disease_info()

    st.success("MobileNetV2 model loaded successfully!")

except Exception as error:

    st.error("Unable to load project files.")

    st.exception(error)

    st.stop()


# ==========================================
# 9. IMAGE UPLOAD
# ==========================================

st.subheader("📷 Upload Plant Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# 10. PREDICTION
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

        with col2:

            st.subheader("🌱 Disease Detection")

            if st.button(
                "Predict Disease",
                type="primary",
                use_container_width=True
            ):

                input_array = preprocess_image(image)

                predictions = model.predict(
                    input_array,
                    verbose=0
                )

                probabilities = predictions[0]

                if len(probabilities) != len(class_names):
                    raise ValueError(
                        "Model output classes do not match "
                        "the number of class names."
                    )

                predicted_index = int(
                    np.argmax(probabilities)
                )

                predicted_class = class_names[predicted_index]

                confidence = float(
                    probabilities[predicted_index]
                )

                st.success("Prediction completed!")

                st.markdown("### Predicted Disease")

                st.write(f"**{predicted_class}**")

                st.markdown("### Confidence Score")

                st.progress(
                    float(np.clip(confidence, 0, 1))
                )

                st.write(
                    f"**{confidence * 100:.2f}%**"
                )

                # Disease details
                description, recommendation = get_disease_details(
                    predicted_class,
                    disease_info
                )

                st.divider()

                st.markdown("### 🔍 Disease Information")

                st.write(description)

                st.markdown("### 💊 Recommendations")

                st.write(recommendation)

                # Top 3 predictions
                st.divider()

                st.markdown("### 📊 Top 3 Predictions")

                top_indices = np.argsort(
                    probabilities
                )[-3:][::-1]

                for index in top_indices:

                    score = float(probabilities[index])

                    st.write(
                        f"**{class_names[index]}**"
                    )

                    st.progress(
                        float(np.clip(score, 0, 1))
                    )

                    st.caption(
                        f"Confidence: {score * 100:.2f}%"
                    )

                st.info(
                    "This is an AI-generated prediction. "
                    "Please consult an agricultural expert "
                    "before applying treatment."
                )

    except Exception as error:

        st.error("Error while processing the uploaded image.")

        st.exception(error)

else:

    st.info(
        "Upload a plant leaf image to detect its disease."
    )


# ==========================================
# 11. PROJECT FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    **Plant Disease Detection Using Deep Learning**

    Technologies:
    - Python
    - TensorFlow
    - MobileNetV2
    - Streamlit
    - Computer Vision
    """
)

st.caption(
    "Academic Project | AI & Data Science"
)



        
