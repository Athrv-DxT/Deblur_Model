import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


st.set_page_config(page_title="Text Deblurring AI", layout="centered")

st.title("Text Deblurring using Deep Learning")
st.markdown(
    "Upload a blurred text image and this model will attempt to restore clarity "
    "and extract readable text."
)

class UNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU()
        )

        self.pool = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU()
        )

        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.dec = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.pool(x1)
        x3 = self.enc2(x2)
        x4 = self.up(x3)
        return self.dec(x4)


@st.cache_resource
def load_model():
    model = UNet()
    model.load_state_dict(torch.load("text_deblur_model.pth", map_location="cpu"))
    model.eval()
    return model


model = load_model()

def ocr_text(img):
    img = (img * 255).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return pytesseract.image_to_string(thresh, config="--psm 6")


uploaded_file = st.file_uploader("Upload a blurred image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Blurred Input", use_column_width=True)

    # Preprocess
    img = np.array(image) / 255.0
    tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()

    # Inference
    with torch.no_grad():
        output = model(tensor)

    # Normalize output from [-1,1] → [0,1]
    restored = (output.squeeze().permute(1, 2, 0).numpy() + 1) / 2
    restored = np.clip(restored, 0, 1)

    # Display result
    st.subheader("Restored Image")
    st.image(restored, use_column_width=True)

    # OCR Output
    st.subheader("📝 OCR Result")
    ocr_result = ocr_text(restored)
    st.text(ocr_result)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.markdown(
    "**Project:** Deep Learning–Based Text Deblurring  \n"
    "Built using PyTorch, U-Net architecture, and OCR."
)
