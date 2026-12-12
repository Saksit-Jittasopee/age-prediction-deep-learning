from pathlib import Path
import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

st.set_page_config(page_title="Age Prediction", layout="wide")


class AgePredictorCNN(nn.Module):
    def __init__(self):
        super(AgePredictorCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(__file__).resolve().parent / "age_prediction_model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = AgePredictorCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, device


@st.cache_resource
def load_face_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"Failed to load Haar cascade from {cascade_path}")
    return cascade


transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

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
        pad_x = int(w * 0.20)
        pad_top = int(h * 0.30)
        pad_bottom = int(h * 0.15)

        x_pad = max(0, x - pad_x)
        y_pad = max(0, y - pad_top)
        x2_pad = min(cv2_img.shape[1], x + w + pad_x)
        y2_pad = min(cv2_img.shape[0], y + h + pad_bottom)

        cv2.rectangle(cv2_img, (x_pad, y_pad), (x2_pad, y2_pad), (255, 0, 0), 2)
        face_img = cv2_img[y_pad:y2_pad, x_pad:x2_pad]

        if face_img.size > 0:
            try:
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(face_rgb)
                input_tensor = transform(pil_image).unsqueeze(0).to(device)

                with torch.no_grad():
                    output = model(input_tensor)
                    age = float(np.clip(output.item(), 1.0, 116.0))
                    predictions.append(age)

                label_y = max(25, y_pad - 10)
                cv2.putText(
                    cv2_img,
                    f"Age: {age:.1f}",
                    (x_pad, label_y),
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
