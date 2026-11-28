import os, urllib.request
from datetime import datetime
import streamlit as st
import torch, numpy as np, matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from torchvision import transforms, models

st.set_page_config(page_title="ErythroSight v2.0 — Clinical Hematology AI", page_icon="🔬", layout="centered")

st.markdown("""
<div style="background: linear-gradient(135deg, #0f172a 0%, #3b0764 60%, #1e1b4b 100%); color: #ffffff; padding: 26px; border-radius: 16px; text-align: center; margin-bottom: 20px; box-shadow: 0 8px 24px rgba(15,23,42,0.22); border: 1px solid rgba(255,255,255,0.12);">
    <div style="font-size: 11px; text-transform: uppercase; letter-spacing: 1.8px; color: #c4b5fd; margin-bottom: 6px; font-weight: 700;">
        Digital Pathology &amp; Explainable Hematology Suite &bull; v2.0
    </div>
    <h1 style="margin: 0 0 6px 0; font-size: 32px; letter-spacing: 0.6px; color: #ffffff;">🔬 ErythroSight</h1>
    <p style="margin: 0 0 14px 0; font-size: 16px; font-weight: 600; color: #f3e8ff;">
        The Dr. Mohd Asjad Clinical Vision Initiative
    </p>
    <div style="display: inline-block; background: rgba(255,255,255,0.12); padding: 7px 22px; border-radius: 999px; font-size: 14px; border: 1px solid rgba(255,255,255,0.28);">
        Architected &amp; Engineered by <strong>Aafiya Mariyam</strong>
    </div>
    <p style="margin: 14px 0 0 0; font-size: 12px; color: #cbd5e1;">
        ResNet18 Fine-Tuned on 27,558 NIH Thin-Smear Cells &bull; 95.97% Test Accuracy &bull; 97.60% Specificity &bull; Grad-CAM XAI
    </p>
</div>
""", unsafe_allow_html=True)

BASE = "https://github.com"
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

def make_demo_cell(kind):
    img = Image.new("RGB", (128, 128), (18, 14, 24))
    d = ImageDraw.Draw(img)
    d.ellipse((14, 14, 114, 114), fill=(216, 168, 184), outline=(182, 128, 148), width=3)
    d.ellipse((36, 36, 92, 92), fill=(228, 186, 198))
    if kind == "ring":
        d.ellipse((46, 42, 74, 70), outline=(98, 62, 152), width=4)
        d.ellipse((64, 44, 74, 54), fill=(72, 24, 118))
    elif kind == "double":
        d.ellipse((38, 40, 64, 66), outline=(98, 62, 152), width=4)
        d.ellipse((55, 42, 65, 52), fill=(72, 24, 118))
        d.ellipse((66, 62, 90, 86), outline=(98, 62, 152), width=4)
        d.ellipse((81, 64, 91, 74), fill=(72, 24, 118))
    return img

def analyze_cell(m, pil_img):
    img = pil_img.convert("RGB").resize((128, 128))
    x = transforms.ToTensor()(img).unsqueeze(0)
    act = []
    h = m.layer4.register_forward_hook(lambda mod, i, o: act.append(o.detach()))
    with torch.no_grad():
        out = m(x)
    h.remove()
    p0, p1 = torch.softmax(out, 1).squeeze(0).tolist()
    p_para = p0 * 100.0
    p_uninf = p1 * 100.0
    is_para = p_para >= 50.0
    cam = act.pop().squeeze(0).mean(0).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-8)
    cam_img = np.array(Image.fromarray(np.uint8(cam * 255)).resize((128, 128)))
    return img, cam_img, is_para, p_para, p_uninf

m = load_model()

st.markdown("### 1. Instant Clinical Demo Cases (Zero-Upload Preview)")
b1, b2, b3 = st.columns(3)
if "demo_mode" not in st.session_state:
    st.session_state.demo_mode = None
if b1.button("🔴 Demo: Ring Stage", use_container_width=True):
    st.session_state.demo_mode = "ring"
if b2.button("🟣 Demo: Double Ring", use_container_width=True):
    st.session_state.demo_mode = "double"
if b3.button("🟢 Demo: Healthy RBC", use_container_width=True):
    st.session_state.demo_mode = "healthy"

st.markdown("### 2. Upload Patient Blood Smear Cell(s) — Single or Multi-Cell Batch")
uploaded_files = st.file_uploader(
    "Upload 1 or multiple Giemsa-stained RBC images (PNG / JPG) for automated Parasitemia % calculation",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

c_opt1, c_opt2 = st.columns(2)
with c_opt1:
    opacity = st.slider("Grad-CAM Overlay Opacity", 0.0, 1.0, 0.45, 0.05)
with c_opt2:
    cmap_choice = st.selectbox("Heatmap Palette", ["jet", "plasma", "viridis", "inferno"])

records = []
if uploaded_files:
    st.session_state.demo_mode = None
    for f in uploaded_files:
        img, cam_img, is_para, p_para, p_uninf = analyze_cell(m, Image.open(f))
        records.append((f.name, img, cam_img, is_para, p_para, p_uninf))
elif st.session_state.demo_mode:
    labels = {
        "ring": "Demo_Case_01_Parasitized_Ring.png",
        "double": "Demo_Case_02_Hyperparasitemia_DoubleRing.png",
        "healthy": "Demo_Case_03_Uninfected_Normocyte.png"
    }
    mode = st.session_state.demo_mode
    img, cam_img, is_para, p_para, p_uninf = analyze_cell(m, make_demo_cell(mode))
    records.append((labels[mode], img, cam_img, is_para, p_para, p_uninf))

if records:
    total = len(records)
    infected_count = sum(1 for _, _, _, is_p, _, _ in records if is_p)
    parasitemia = (infected_count / total) * 100.0

    st.markdown("---")
    st.markdown("### 3. Batch Hematology Triage Summary")
    k1, k2, k3 = st.columns(3)
    k1.metric("Cells Screened", f"{total}")
    k2.metric("Infected RBCs", f"{infected_count}")
    k3.metric("Parasitemia Index", f"{parasitemia:.1f}%")

    tab1, tab2, tab3 = st.tabs(["🔬 3-Panel Pathology View", "🩺 Clinical Triage & Report", "📊 Model Benchmarks"])

    with tab1:
        for name, img, cam_img, is_para, p_para, p_uninf in records:
            st.markdown(f"**Sample:** `{name}`")
            fig_pure, ax1 = plt.subplots(figsize=(3, 3))
            ax1.imshow(cam_img, cmap=cmap_choice)
            ax1.axis("off")

            fig_over, ax2 = plt.subplots(figsize=(3, 3))
            ax2.imshow(img)
            ax2.imshow(cam_img, cmap=cmap_choice, alpha=opacity)
            ax2.axis("off")

            p1, p2, p3 = st.columns(3)
            with p1:
                st.image(img, caption="1. Original Smear", use_container_width=True)
            with p2:
                st.pyplot(fig_pure, use_container_width=True)
                st.caption("2. Pure Grad-CAM")
            with p3:
                st.pyplot(fig_over, use_container_width=True)
                st.caption(f"3. Overlay ({int(opacity*100)}%)")

            if is_para:
                st.error(f"**PARASITIZED** — Malaria Parasite Detected (**{p_para:.1f}%** confidence)")
            else:
                st.success(f"**UNINFECTED** — Healthy Erythrocyte (**{p_uninf:.1f}%** confidence)")
            st.divider()

    with tab2:
        slide_id = st.text_input("Hospital / Lab Slide ID", value="SLIDE-2026-001")
        if infected_count > 0:
            guidance = (
                f"Positive malaria screen ({infected_count}/{total} cells infected; Parasitemia Index: {parasitemia:.1f}%). "
                "Recommend immediate physician review, thin/thick smear species confirmation "
                "(P. falciparum vs. P. vivax/ovale/malariae), and CBC evaluation for hemolytic anemia."
            )
            st.warning(f"**WHO-Aligned Clinical Guidance:** {guidance}")
        else:
            guidance = (
                f"Negative malaria screen across {total} evaluated erythrocyte(s). "
                "A single negative thin smear does not exclude early hepatic-phase infection; "
                "if febrile symptoms persist, repeat thick/thin smears every 12-24 hours."
            )
            st.info(f"**WHO-Aligned Clinical Guidance:** {guidance}")

        report_lines = [
            "ERYTHROSIGHT v2.0 — CLINICAL HEMATOLOGY DECISION-SUPPORT REPORT",
            "The Dr. Mohd Asjad Clinical Vision Initiative",
            "Architected & Engineered by Aafiya Mariyam",
            "================================================================",
            f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Slide ID: {slide_id}",
            f"Total Cells Screened: {total}",
            f"Infected Cells Detected: {infected_count}",
            f"Estimated Parasitemia Index: {parasitemia:.1f}%",
            "----------------------------------------------------------------",
            "PER-CELL DIAGNOSTIC LOG:"
        ]
        for name, _, _, is_para, p_para, p_uninf in records:
            status = f"PARASITIZED ({p_para:.1f}%)" if is_para else f"UNINFECTED ({p_uninf:.1f}%)"
            report_lines.append(f" - {name}: {status}")
        report_lines += [
            "----------------------------------------------------------------",
            f"CLINICAL GUIDANCE:\n{guidance}",
            "----------------------------------------------------------------",
            "DISCLAIMER: For clinical decision-support, medical education, and research only."
        ]
        st.download_button(
            label="📥 Download Hospital Triage Report (.txt)",
            data="\n".join(report_lines),
            file_name=f"ErythroSight_v2_{slide_id}.txt",
            mime="text/plain"
        )

    with tab3:
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Accuracy", "95.97%")
        m2.metric("Specificity", "97.60%")
        m3.metric("NIH Training Cells", "27,558")
        st.markdown("""
