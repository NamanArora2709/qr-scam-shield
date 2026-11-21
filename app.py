"""
QR Scam Shield - Modern AI Fraud & Tamper Detection Dashboard
Developed by Naman Arora
"""

import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from qr_pipeline import QRPipeline

# Page setup
st.set_page_config(
    page_title="QR Scam Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Modern minimalist styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Restore and keep the main 3-dot options menu visible */
    #MainMenu, [data-testid="stMainMenu"] {
        visibility: visible !important;
        display: inline-block !important;
    }
    
    /* Target and hide ONLY the Deploy button */
    [data-testid="stToolbarActions"],
    .stAppDeployButton,
    .stDeployButton,
    [data-testid="stDeployButton"] {
        display: none !important;
        visibility: hidden !important;
    }
    
    /* High-Contrast Dual Mode Styling (Dark & Light Mode Compatible) */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38BDF8 0%, #60A5FA 50%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.02em;
        margin-bottom: 0.3rem;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #CBD5E1;
        margin-bottom: 1.8rem;
    }
    
    /* Modern Luminous Status Cards */
    .status-card-safe {
        background: rgba(16, 185, 129, 0.15);
        border: 1.5px solid #10B981;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .status-card-scam {
        background: rgba(239, 68, 68, 0.18);
        border: 1.5px solid #EF4444;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .status-card-raw {
        background: rgba(245, 158, 11, 0.18);
        border: 1.5px solid #F59E0B;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 18px;
    }
    .verdict-title-safe {
        color: #34D399 !important;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
    }
    .verdict-title-scam {
        color: #F87171 !important;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
    }
    .verdict-title-raw {
        color: #FBBF24 !important;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0;
    }
    .confidence-text {
        font-size: 0.95rem;
        color: #E2E8F0 !important;
        margin-top: 6px;
    }
    
    /* Reason Bullets */
    .reason-item {
        font-size: 0.96rem;
        color: #F1F5F9 !important;
        margin-bottom: 8px;
        line-height: 1.45;
    }
    
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    return QRPipeline()


pipeline = load_pipeline()

# Hero Header
st.markdown('<div class="hero-title">🛡️ QR Scam Shield</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Real-time AI detection of phishing URLs, hidden shorteners, malicious payments, and physical sticker tampering.</div>', unsafe_allow_html=True)

# Clean Horizontal Mode Selector (Only renders active mode, camera stays OFF unless chosen)
source_mode = st.radio(
    "Choose Scanning Mode:",
    ["📁 Upload Image", "📷 Live Camera", "🧪 Test Scenarios"],
    horizontal=True,
    label_visibility="collapsed"
)

img_to_process = None

if source_mode == "📁 Upload Image":
    uploaded_file = st.file_uploader(
        "Drop a QR image here (receipt, poster, table sticker, or screen capture):",
        type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded_file is not None:
        pil_img = Image.open(uploaded_file).convert("RGB")
        img_to_process = np.array(pil_img)

elif source_mode == "📷 Live Camera":
    camera_file = st.camera_input("Point camera at a QR code:")
    if camera_file is not None:
        pil_img = Image.open(camera_file).convert("RGB")
        img_to_process = np.array(pil_img)

elif source_mode == "🧪 Test Scenarios":
    sample_options = {
        "🟢 Authentic Retail QR": "dataset/real/real_orig_QRCode002.jpg",
        "🟢 Authentic Website (Wikipedia)": "dataset/real/real_synth_0001.jpg",
        "🔴 URL Shortener Scam (is.gd)": "dataset/scam/scam_shortener_0001.jpg",
        "🔴 Phishing Link (Fake Bank)": "dataset/scam/scam_phish_0001.jpg",
        "🔴 Physical Sticker Tamper (Overlay)": "dataset/scam/scam_tamper_0001.jpg",
        "🔴 UPI Payment Fraud (Fake Bill)": "dataset/scam/scam_upi_0001.jpg"
    }
    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        choice = st.selectbox("Pick a preloaded test scenario:", list(sample_options.keys()))
        sample_path = sample_options[choice]
        if os.path.exists(sample_path):
            img_bgr = cv2.imread(sample_path)
            img_to_process = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Processing & Display Section
if img_to_process is not None:
    cv_img = cv2.cvtColor(img_to_process, cv2.COLOR_RGB2BGR)

    with st.spinner("Analyzing QR code structure and threat signals..."):
        result = pipeline.run(cv_img)

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #E2E8F0;'/>", unsafe_allow_html=True)

    col_visual, col_verdict = st.columns([1, 1.2], gap="large")

    with col_visual:
        st.markdown("##### 📸 Localized QR Code")
        if result["success"]:
            annotated = img_to_process.copy()
            x1, y1, x2, y2 = result["detection"]["box"]
            v = result["verdict"]
            v_status = v.get("status", "scam" if v.get("is_scam") else "safe")

            if v_status in ["scam", "clipped_damage", "tampered"]:
                box_color = (239, 68, 68)   # Red
                label = "THREAT"
            elif v_status == "raw_data":
                box_color = (245, 158, 11)  # Amber
                label = "RAW DATA"
            elif v_status == "unreadable":
                box_color = (245, 158, 11)  # Amber
                label = "UNREADABLE"
            else:
                box_color = (16, 185, 129)  # Emerald Green
                label = "SAFE"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 3)
            banner_w = 140 if v_status in ["scam", "clipped_damage", "tampered"] else 110
            cv2.rectangle(annotated, (x1, max(0, y1 - 28)), (x1 + banner_w, y1), box_color, -1)
            cv2.putText(annotated, label, (x1 + 8, max(18, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            st.image(annotated, use_container_width=True)
        else:
            st.image(img_to_process, use_container_width=True)

    with col_verdict:
        v = result["verdict"]

        if not result["success"]:
            det_msg = result.get("detection", {}).get("message", "YOLO could not detect any QR pattern in this image.")
            st.warning(f"⚠️ **Detection Diagnostic**: {det_msg}\n\n💡 **Tip**: Ensure all 3 corner finder patterns and surrounding white quiet zones are within camera view.")
        else:
            v_status = v.get("status", "scam" if v.get("is_scam") else "safe")

            # Multi-State Security Verdict Banner
            if v_status == "scam":
                if result.get("features", {}).get("p2p_transfer_flag", 0) == 1:
                    v_title = "🚨 Reverse Payment Scam Trap Detected"
                else:
                    v_title = "🚨 Threat Detected: Malicious / Quishing Scam"
                st.markdown(f"""
                <div class="status-card-scam">
                    <div class="verdict-title-scam">{v_title}</div>
                    <div class="confidence-text">Confidence: <b>{v['confidence']}%</b> &nbsp;|&nbsp; Scam Risk Score: <b>{v['scam_probability']}%</b></div>
                </div>
                """, unsafe_allow_html=True)
            elif v_status == "clipped_damage":
                st.markdown(f"""
                <div class="status-card-scam">
                    <div class="verdict-title-scam">🚨 Security Alert: Edge-Clipped / Tampered QR</div>
                    <div class="confidence-text">Confidence: <b>{v['confidence']}%</b> &nbsp;|&nbsp; Tamper Risk Score: <b>{v['scam_probability']}%</b></div>
                </div>
                """, unsafe_allow_html=True)
            elif v_status == "tampered":
                st.markdown(f"""
                <div class="status-card-scam">
                    <div class="verdict-title-scam">🚨 Threat Detected: Physical Sticker Overlay / Tampering</div>
                    <div class="confidence-text">Confidence: <b>{v['confidence']}%</b> &nbsp;|&nbsp; Tamper Risk Score: <b>{v['scam_probability']}%</b></div>
                </div>
                """, unsafe_allow_html=True)
            elif v_status == "unreadable":
                st.markdown(f"""
                <div class="status-card-raw">
                    <div class="verdict-title-raw">⚠️ Unreadable / Unverifiable QR Symbol</div>
                    <div class="confidence-text">Status: <b>Verification Blocked</b> &nbsp;|&nbsp; Symbol Degraded or Blurry</div>
                </div>
                """, unsafe_allow_html=True)
            elif v_status == "raw_data":
                st.markdown(f"""
                <div class="status-card-raw">
                    <div class="verdict-title-raw">ℹ️ Non-Standard / Cryptic Data (Not a Web Link)</div>
                    <div class="confidence-text">Status: <b>Valid QR Structure</b> &nbsp;|&nbsp; Format: <b>Internal Token / Cryptographic Signature</b></div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-card-safe">
                    <div class="verdict-title-safe">✅ Verified Safe & Authentic</div>
                    <div class="confidence-text">Confidence: <b>{v['confidence']}%</b> &nbsp;|&nbsp; Scam Risk Score: <b>{v['scam_probability']}%</b></div>
                </div>
                """, unsafe_allow_html=True)

            # Decoded Content Card
            st.markdown("##### 🔗 Decoded Content")
            payload = result["decoded_payload"]
            if payload in ["UNREADABLE_OR_EMPTY", ""]:
                st.info("⚠️ **Payload Unreadable**: Decoders could not read text. Common in severe physical tampering or damaged quiet zones.")
            else:
                st.code(payload, language="text")

            # Key Reasons
            st.markdown("##### 🛡️ Analysis Insights")
            for r in v["reasons"]:
                if v_status in ["scam", "clipped_damage", "tampered"]:
                    icon = "❌"
                elif v_status in ["raw_data", "unreadable"]:
                    icon = "ℹ️"
                else:
                    icon = "✔️"
                st.markdown(f"<div class='reason-item'>{icon} {r}</div>", unsafe_allow_html=True)

    # Clean, Collapsible Technical Details
    if result["success"]:
        st.markdown("<br/>", unsafe_allow_html=True)
        with st.expander("🔍 View Technical Diagnostics & Feature Breakdown", expanded=False):
            f = result["features"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Blur Score", f"{f.get('blur_score', 0):.1f}")
            c2.metric("Edge Density", f"{f.get('edge_density', 0):.4f}")
            c3.metric("Contrast", f"{f.get('contrast', 0):.2f}")
            c4.metric("Finder Patterns", int(f.get("finder_patterns_count", 0)))

            c5, c6, c7, c8 = st.columns(4)
            c5.metric("Shortener Flag", "YES (1)" if f.get("shortener_flag") == 1 else "No (0)")
            c6.metric("Phish Keywords", "YES (1)" if f.get("suspicious_keyword_flag") == 1 else "No (0)")
            c7.metric("UPI Payment Flag", "YES (1)" if f.get("is_upi_flag") == 1 else "No (0)")
            c8.metric("Decoder Status", result["decoder_method"])

st.markdown("<hr style='margin: 2.5rem 0 1rem 0; border: none; border-top: 1px solid #E2E8F0;'/>", unsafe_allow_html=True)
st.caption("QR Scam Shield v2.0 • Multi-Modal Computer Vision & Threat Defense | Developed by Naman Arora")
