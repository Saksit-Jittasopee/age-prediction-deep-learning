from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from model import (
    crop_face,
    get_eval_transform,
    load_trained_model,
    predict_age_pil,
)

st.set_page_config(page_title="Age Prediction", layout="wide")


@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "age_prediction_model.pth"
    return load_trained_model(model_path)


@st.cache_resource
def load_face_cascade():
    if not hasattr(cv2, "CascadeClassifier"):
        raise RuntimeError(
            f"OpenCV {getattr(cv2, '__version__', 'unknown')} does not include "
            "CascadeClassifier. Please use opencv-python-headless<5.0.0."
        )
    local_xml = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"
    if local_xml.exists():
        cascade_path = str(local_xml)
    else:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
    return cascade


transform = get_eval_transform()

st.title("Age Prediction using Deep Learning")

try:
    model, device = load_model()
    face_cascade = load_face_cascade()
except Exception as e:
    st.error(f"Failed to initialize model: {e}")
    st.stop()

tab_camera, tab_upload = st.tabs(["📷 Camera", "📁 Upload Image"])

with tab_camera:
    camera_buffer = st.camera_input("Take a picture to predict age")

with tab_upload:
    upload_buffer = st.file_uploader(
        "Upload a photo", type=["jpg", "jpeg", "png", "webp"]
    )

img_file_buffer = upload_buffer if upload_buffer is not None else camera_buffer

if img_file_buffer is not None:
    bytes_data = img_file_buffer.getvalue()
    cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)

    if cv2_img is None:
        st.error("Could not decode the image. Please try another photo.")
        st.stop()

    gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40)
        )

    predictions = []

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        face_img, (x1, y1, x2, y2) = crop_face(cv2_img, x, y, w, h)
        cv2.rectangle(cv2_img, (x1, y1), (x2, y2), (255, 0, 0), 2)

        if face_img.size > 0:
            try:
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(face_rgb)
                age = predict_age_pil(
                    model, pil_image, device, transform=transform, use_tta=True
                )
                predictions.append(age)

                label_y = max(25, y1 - 10)
                cv2.putText(
                    cv2_img,
                    f"Age: {age:.1f}",
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            except Exception as e:
                st.warning(f"Prediction failed for face #{idx}: {e}")

    col_img, col_info = st.columns([1, 1])

    with col_img:
        st.image(
            cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )

    with col_info:
        st.markdown("### 📊 Prediction")
        if predictions:
            for idx, age in enumerate(predictions, start=1):
                prefix = f"Face #{idx}: " if len(predictions) > 1 else ""
                st.markdown(
                    f"<h1 style='text-align: center; color: #4CAF50;'>{prefix}{age:.1f} Years Old</h1>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<h3 style='text-align: center;'>Cannot detect face</h3>",
                unsafe_allow_html=True,
            )
