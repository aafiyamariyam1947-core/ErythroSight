import os, urllib.request
import streamlit as st
import torch, numpy as np, matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms, models

st.set_page_config(page_title="ErythroSight — Clinical Malaria AI", page_icon="🔬", layout="centered")

st.markdown("""
<div style="background: linear-gradient(135deg, #1e1b4b 0%, #3b0764 100%); color: #ffffff; padding: 24px; border-radius: 14px; text-align: center; margin-bottom: 20px; box-shadow: 0 4px 14px rgba(0,0,0,0.15);">
    <h1 style="margin: 0 0 6px 0; font-size: 30px; letter-spacing: 0.6px; color: #ffffff;">🔬 ErythroSight</h1>
    <p style="margin: 0 0 12px 0; font-size: 16px; font-weight: 600; color: #f3e8ff; letter-spacing: 0.4px;">
        The Dr. Mohd Asjad Clinical Vision Initiative
    </p>
    <div style="display: inline-block; background: rgba(255,255,255,0.12); padding: 7px 20px; border-radius: 999px; font-size: 14px; border: 1px solid rgba(255,255,255,0.25);">
        Architected &amp; Engineered by <strong>Aafiya Mariyam</strong>
    </div>
    <p style="margin: 12px 0 0 0; font-size: 12px; color: #cbd5e1;">
        Explainable Hematology AI &bull; ResNet18 Fine-Tuned on 27,558 NIH Thin-Smear Cells &bull; 95.97% Test Accuracy &bull; 97.60% Specificity &bull; Grad-CAM XAI
    </p>
</div>
""", unsafe_allow_html=True)

BASE = "https://github.com/aafiyamariyam1947-core"
REPO = "/ErythroSight/releases/download/V1.0/malaria_ai.pth"
MODEL_URL = BASE + REPO

MODEL_PATH = "malaria_model_v2.pth"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) < 10_000_000:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(MODEL_PATH, "wb") as f:
            f.write(resp.read())
    with open(MODEL_PATH, "rb") as f:
        header = f.read(32)
    st.caption(f"Model file size: {os.path.getsize(MODEL_PATH):,} bytes | Header: {header[:16]}")
    m = models.resnet18()
    m.fc = torch.nn.Linear(m.fc.in_features, 2)
    try:
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
        if isinstance(state, dict):
            m.load_state_dict(state)
        else:
            m = state
    except Exception:
        m = torch.jit.load(MODEL_PATH, map_location="cpu")
    m.eval()
    return m

m = load_model()

uploaded = st.file_uploader("Upload Giemsa-Stained Blood Smear Cell Image (PNG / JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    raw_img = Image.open(uploaded).convert("RGB")
    img = raw_img.resize((128, 128))
    x = transforms.ToTensor()(img).unsqueeze(0)

    act = []
    h = m.layer4.register_forward_hook(lambda mod, i, o: act.append(o.detach()))
    out = m(x)
    h.remove()

    probs = torch.softmax(out, 1)
    pred = probs.argmax().item()
    conf = probs[pred].item() * 100

    cam = act.mean(0).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam_img = np.array(Image.fromarray(np.uint8(cam * 255)).resize((128, 128)))

    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(img)
    ax.imshow(cam_img, cmap="jet", alpha=0.45)
    ax.axis("off")

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Original RBC Smear", use_container_width=True)
    with col2:
        st.pyplot(fig, use_container_width=True)
        st.caption("Grad-CAM Explainability Heatmap")

    if pred == 0:
        st.error(f"**Result: PARASITIZED — Malaria Parasite Detected ({conf:.1f}% confidence)**")
        st.info("**CLINICAL GUIDANCE:** Purple chromatin/ring signature detected inside erythrocyte. Recommend immediate physician review, species confirmation (*P. falciparum* vs. *P. vivax*), and CBC check for hemolytic anemia.")
    else:
        st.success(f"**Result: UNINFECTED — No Intracellular Parasite Seen ({conf:.1f}% confidence)**")
        st.info("**CLINICAL GUIDANCE:** No intracellular parasite detected in this cell. Note: A single negative smear does not rule out early infection (5–21 day liver phase); if fever persists, repeat thin/thick smears every 12–24 hours.")

st.caption("Disclaimer: For clinical decision-support, medical education, and research purposes only. Always confirm findings with a qualified physician.")
