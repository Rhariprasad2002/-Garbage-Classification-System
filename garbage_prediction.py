import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import cv2

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="Garbage Classification", page_icon="♻️", layout="centered")
st.title("♻️ Garbage Classification System (5 Classes)")
st.markdown("""
Upload an image or use your webcam to classify waste into:
**Cardboard, Glass, Metal, Paper, Plastic**
""")

# -----------------------------
# Load Model & Labels
# -----------------------------
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("garbage_classification_model.h5", compile=False)
    with open("class_labels.json", "r") as f:
        labels = json.load(f)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model, labels

model, class_labels = load_model_and_labels()
st.sidebar.success(f"✅ Model Loaded Successfully ({len(class_labels)} Classes)")

# -----------------------------
# Prediction Function
# -----------------------------
def predict_image(img):
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array, verbose=0)
    predicted_index = np.argmax(prediction)
    predicted_label = class_labels[predicted_index]
    confidence = np.max(prediction) * 100
    return predicted_label, confidence, prediction[0]

# -----------------------------
# Sidebar Mode Selection
# -----------------------------
mode = st.sidebar.radio("Choose Input Mode", ["📁 Upload Image", "🎥 Use Webcam"])

# -----------------------------
# Upload Image Mode
# -----------------------------
if mode == "📁 Upload Image":
    uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        label, confidence, probs = predict_image(image)
        st.success(f"**Predicted Class:** {label}")
        st.info(f"**Confidence:** {confidence:.2f}%")

        st.subheader("🔍 Class Probabilities")
        for i, lbl in enumerate(class_labels):
            st.write(f"{lbl}: {probs[i]*100:.2f}%")
    else:
        st.warning("Please upload an image to classify.")

# -----------------------------
# Webcam Mode
# -----------------------------
elif mode == "🎥 Use Webcam":
    st.markdown("### Capture an image from your webcam")
    camera_input = st.camera_input("Take a picture")

    if camera_input:
        image = Image.open(camera_input).convert("RGB")
        st.image(image, caption="Captured Image", use_container_width=True)

        label, confidence, probs = predict_image(image)
        st.success(f"**Predicted Class:** {label}")
        st.info(f"**Confidence:** {confidence:.2f}%")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("Built with ❤️ using TensorFlow, OpenCV & Streamlit")
