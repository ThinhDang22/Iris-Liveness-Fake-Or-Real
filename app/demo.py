import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from model import create_model
from transforms import get_eval_transforms


@st.cache_resource
def load_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)
    model_name = ckpt.get("model_name", "efficientnet_b0")
    image_size = int(ckpt.get("image_size", 224))
    threshold = float(ckpt.get("threshold", 0.5))

    model = create_model(model_name, pretrained=False, num_outputs=1)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, device, model_name, image_size, threshold


st.set_page_config(page_title="Iris Liveness Detection", layout="centered")
st.title("Iris Liveness Detection")
st.write("Upload ảnh mống mắt để dự đoán **Real/Live** hoặc **Fake/Attack**.")

model_path = st.text_input("Model path", value=str(ROOT / "models" / "best_model.pth"))
uploaded = st.file_uploader("Upload iris image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
manual_threshold = st.slider("Threshold", min_value=0.01, max_value=0.99, value=0.50, step=0.01)
use_saved_threshold = st.checkbox("Use threshold saved in checkpoint", value=True)

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    if not Path(model_path).exists():
        st.error("Không tìm thấy model. Hãy train trước để có models/best_model.pth")
    else:
        model, device, model_name, image_size, saved_threshold = load_model(model_path)
        threshold = saved_threshold if use_saved_threshold else manual_threshold
        transform = get_eval_transforms(image_size)
        x = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            score = float(torch.sigmoid(model(x)).cpu().numpy().reshape(-1)[0])

        pred = "REAL / LIVE" if score >= threshold else "FAKE / ATTACK"
        st.metric("Live score", f"{score:.4f}")
        st.write("Threshold:", threshold)
        st.subheader(f"Prediction: {pred}")

        if score >= threshold:
            st.success("Model dự đoán ảnh là mống mắt thật/live.")
        else:
            st.warning("Model dự đoán ảnh là mống mắt giả/attack.")
