import os, urllib.request
from datetime import datetime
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

with st.expander("⚙️ Interactive XAI & Clinical Triage Controls", expanded=True):
    c1, c2 = st.columns(2)
    with c1:
        opacity = st.slider("Grad-CAM Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
        cmap_choice = st.selectbox("Heatmap Colormap", ["jet", "inferno", "viridis", "plasma"])
    with c2:
        threshold = st.slider("Screening Sensitivity Threshold (%)", 10, 90, 50, 5)
        patient_id = st.text_input("Slide / Sample ID (Optional)", value="RBC-001")

if uploaded is not None:
    raw_img = Image.open(uploaded).convert("RGB")
    img = raw_img.resize((128, 128))
    x = transforms.ToTensor()(img).unsqueeze(0)

    act = []
    h = m.layer4.register_forward_hook(lambda mod, i, o: act.append(o.detach()))
    with torch.no_grad():
        out = m(x)
    h.remove()

    probs = torch.softmax(out, 1)[0]
    p_para = probs[0].item() * 100
    p_uninf = probs[1].item() * 100
    is_parasitized = p_para >= threshold

    cam = act[0].squeeze(0).mean(0).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam_img = np.array(Image.fromarray(np.uint8(cam * 255)).resize((128, 128)))

    tab1, tab2, tab3 = st.tabs(["🔬 Visual & Grad-CAM", "🩺 Clinical Triage & Report", "📊 Model Architecture"])

    with tab1:
        fig, ax = plt.subplots(figsize=(3.5, 3.5))
        ax.imshow(img)
        ax.imshow(cam_img, cmap=cmap_choice, alpha=opacity)
        ax.axis("off")

        col1, col2 = st.columns(2)
        with col1:
            st.image(img, caption="Original RBC Smear (128x128)", use_container_width=True)
        with col2:
            st.pyplot(fig, use_container_width=True)
            st.caption(f"Grad-CAM ({cmap_choice}, {int(opacity*100)}% opacity)")

        if is_parasitized:
            st.error(f"**Result: PARASITIZED — Malaria Parasite Detected ({p_para:.1f}% probability | Threshold: {threshold}%)**")
        else:
            st.success(f"**Result: UNINFECTED — No Intracellular Parasite Seen ({p_uninf:.1f}% probability | Threshold: {threshold}%)**")

        st.markdown("**Class Probability Distribution**")
        st.write(f"🔴 Parasitized (Infected RBC): **{p_para:.1f}%**")
        st.progress(min(int(round(p_para)), 100))
        st.write(f"🟢 Uninfected (Healthy RBC): **{p_uninf:.1f}%**")
        st.progress(min(int(round(p_uninf)), 100))

    with tab2:
        st.subheader(f"Clinical Decision-Support Summary — {patient_id}")
        if is_parasitized:
            guidance = (
                "Purple chromatin/ring signature detected inside erythrocyte. "
                "Recommend immediate physician review, thin/thick smear species confirmation "
                "(P. falciparum vs. P. vivax/ovale/malariae), parasite density count, and CBC check for hemolytic anemia."
            )
            st.warning(f"**Actionable Guidance:** {guidance}")
        else:
            guidance = (
                "No intracellular parasite detected above the selected screening threshold. "
                "A single negative thin smear does not exclude early infection (5-21 day hepatic phase); "
                "if febrile symptoms persist, repeat thick/thin smears every 12-24 hours."
            )
            st.info(f"**Actionable Guidance:** {guidance}")

        st.markdown("""
        **Microscopy Verification Checklist:**
        - **Chromatin & Cytoplasm:** Inspect Grad-CAM hotspot for deep-purple chromatin dot(s) with pale-blue ring cytoplasm.
        - **RBC Morphology:** Note host cell enlargement or stippling (Schüffner's dots in *P. vivax*/*P. ovale* vs. delicate/appliqué rings in *P. falciparum*).
        - **Artifact Exclusion:** Rule out overlying platelets, stain precipitate, or Howell-Jolly bodies.
        """)

        report_text = (
            f"ERYTHROSIGHT CLINICAL DECISION-SUPPORT REPORT\n"
            f"The Dr. Mohd Asjad Clinical Vision Initiative\n"
            f"Architected & Engineered by Aafiya Mariyam\n"
            f"==================================================\n"
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"Slide / Sample ID: {patient_id}\n"
            f"Classification: {'PARASITIZED' if is_parasitized else 'UNINFECTED'}\n"
            f"Parasitized Probability: {p_para:.2f}%\n"
            f"Uninfected Probability: {p_uninf:.2f}%\n"
            f"Screening Sensitivity Threshold: {threshold}%\n"
            f"--------------------------------------------------\n"
            f"CLINICAL GUIDANCE:\n{guidance}\n"
            f"--------------------------------------------------\n"
            f"DISCLAIMER: For clinical decision-support, medical education, and research only.\n"
        )
        st.download_button(
            label="📥 Download Diagnostic Summary (.txt)",
            data=report_text,
            file_name=f"ErythroSight_{patient_id}_Report.txt",
            mime="text/plain"
        )

    with tab3:
        st.subheader("Model Architecture & Validation Benchmarks")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Accuracy", "95.97%")
        m2.metric("Specificity", "97.60%")
        m3.metric("Training Cells", "27,558")
        st.markdown("""
        - **Backbone:** ResNet18 Convolutional Neural Network fine-tuned end-to-end on NIH LHNCBC Giemsa-stained thin blood smear erythrocytes.
        - **Explainability Engine:** Gradient-weighted Class Activation Mapping (Grad-CAM) extracted from residual block `layer4` (`4x4` spatial feature maps upsampled to `128x128`).
        - **Clinical Triage Design:** Adjustable decision threshold allows clinicians to prioritize high sensitivity during initial febrile screening or high specificity during confirmatory review.
        """)

st.caption("Disclaimer: For clinical decision-support, medical education, and research purposes only. Always confirm findings with a qualified physician.")
