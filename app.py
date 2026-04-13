"""
app.py
=======
Step 7 — Streamlit Web UI

🌿 Smart Plant Health Detection System
A farmer-friendly interface to:
  1. Upload a leaf image
  2. Select model and language
  3. Get instant disease detection results
  4. View treatment suggestions
  5. Enable Text-to-Speech output

Run with:
    streamlit run app.py
"""

import os
import sys
import json
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Page configuration (must be FIRST Streamlit call) ────────────────────────
st.set_page_config(
    page_title="🌿 Smart Plant Health Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (premium farmer-friendly dark theme) ───────────────────────────
st.markdown("""
<style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');

    /* ── Root Variables ── */
    :root {
        --green-primary:   #22c55e;
        --green-dark:      #15803d;
        --green-light:     #bbf7d0;
        --amber:           #f59e0b;
        --red:             #ef4444;
        --bg-dark:         #0f1a0f;
        --bg-card:         #132B13;
        --bg-card2:        #1a3a1a;
        --text-primary:    #f0fdf4;
        --text-secondary:  #86efac;
        --border-color:    #166534;
    }

    /* ── Global Reset ── */
    html, body, .stApp {
        background-color: var(--bg-dark) !important;
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }

    /* ── Hide Streamlit branding ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1f0d 0%, #132B13 100%) !important;
        border-right: 1px solid var(--border-color);
    }

    /* ── Main Header ── */
    .main-header {
        text-align: center;
        padding: 2rem 1rem 1.5rem;
        background: linear-gradient(135deg, #0d2e0d 0%, #1a4a1a 50%, #0d2e0d 100%);
        border-radius: 16px;
        border: 1px solid var(--border-color);
        margin-bottom: 2rem;
        animation: fadeIn 0.8s ease-in;
    }
    .main-header h1 {
        font-family: 'Outfit', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #22c55e, #86efac, #4ade80);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #86efac;
        font-size: 1.05rem;
        margin-top: 0.5rem;
        font-weight: 400;
    }

    /* ── Upload Zone ── */
    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 2px dashed var(--green-primary) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        transition: all 0.3s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #4ade80 !important;
        background: var(--bg-card2) !important;
    }

    /* ── Result Cards ── */
    .result-card {
        background: linear-gradient(135deg, #132B13 0%, #1a3a1a 100%);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 1.5rem;
        margin: 0.75rem 0;
        animation: slideUp 0.5s ease-out;
        box-shadow: 0 4px 24px rgba(34,197,94,0.08);
    }
    .result-card:hover {
        border-color: var(--green-primary);
        box-shadow: 0 6px 32px rgba(34,197,94,0.15);
        transform: translateY(-2px);
        transition: all 0.3s ease;
    }

    /* ── Health Badges ── */
    .badge-healthy {
        display: inline-block;
        background: linear-gradient(135deg, #15803d, #22c55e);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.5px;
        box-shadow: 0 2px 12px rgba(34,197,94,0.4);
    }
    .badge-diseased {
        display: inline-block;
        background: linear-gradient(135deg, #991b1b, #ef4444);
        color: white;
        padding: 0.4rem 1.2rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.1rem;
        letter-spacing: 0.5px;
        box-shadow: 0 2px 12px rgba(239,68,68,0.4);
    }
    .badge-moderate {
        display: inline-block;
        background: linear-gradient(135deg, #92400e, #f59e0b);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-severe {
        display: inline-block;
        background: linear-gradient(135deg, #7f1d1d, #dc2626);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .badge-none {
        display: inline-block;
        background: linear-gradient(135deg, #14532d, #16a34a);
        color: white;
        padding: 0.3rem 1rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
    }

    /* ── Metric Cards ── */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
        flex-wrap: wrap;
    }
    .metric-box {
        flex: 1;
        min-width: 120px;
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-box .label {
        font-size: 0.8rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }
    .metric-box .value {
        font-size: 1.6rem;
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
        color: var(--green-primary);
    }

    /* ── Confidence Bar ── */
    .conf-bar-container {
        background: #1f3f1f;
        border-radius: 999px;
        height: 12px;
        overflow: hidden;
        margin: 0.5rem 0;
    }
    .conf-bar-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #22c55e, #4ade80);
        transition: width 1s ease;
    }
    .conf-bar-fill.danger {
        background: linear-gradient(90deg, #dc2626, #ef4444);
    }

    /* ── Treatment Box ── */
    .treatment-box {
        background: rgba(15, 120, 60, 0.12);
        border-left: 4px solid var(--green-primary);
        border-radius: 0 10px 10px 0;
        padding: 1rem 1.2rem;
        margin-top: 0.5rem;
        white-space: pre-line;
        line-height: 1.9;
        color: #d1fae5;
    }
    .desc-box {
        background: rgba(37, 99, 235, 0.08);
        border-left: 4px solid #3b82f6;
        border-radius: 0 10px 10px 0;
        padding: 1rem 1.2rem;
        margin-top: 0.5rem;
        line-height: 1.7;
        color: #dbeafe;
    }

    /* ── Section Headers ── */
    .section-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: var(--text-secondary);
        margin-bottom: 0.4rem;
    }

    /* ── Top-K Probability Rows ── */
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.4rem 0;
        border-bottom: 1px solid rgba(22,101,52,0.3);
        font-size: 0.88rem;
    }
    .prob-name { flex: 1; color: #a7f3d0; }
    .prob-pct  { width: 55px; text-align: right; font-weight: 600; color: #4ade80; }

    /* ── Animations ── */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(-10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes slideUp {
        from { opacity: 0; transform: translateY(20px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50%       { opacity: 0.6; }
    }
    .pulse { animation: pulse 1.5s infinite; }

    /* ── Streamlit Overrides ── */
    .stButton > button {
        background: linear-gradient(135deg, #15803d, #22c55e) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        width: 100%;
        transition: all 0.2s ease !important;
        box-shadow: 0 2px 12px rgba(34,197,94,0.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 20px rgba(34,197,94,0.5) !important;
    }
    .stSelectbox > div > div, .stRadio > div {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stExpander"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-color) !important;
        border-radius: 10px !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-card) !important;
        border-radius: 10px !important;
    }
    .stTabs [data-baseweb="tab"] {
        color: var(--text-secondary) !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--green-primary) !important;
        border-bottom-color: var(--green-primary) !important;
    }
    div[data-testid="stMarkdownContainer"] p {
        color: var(--text-primary);
    }
    .stImage img {
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
</style>
""", unsafe_allow_html=True)


# ── Language Strings ──────────────────────────────────────────────────────────
LANG_STRINGS = {
    "en": {
        "title":          "🌿 Smart Plant Health Detection System",
        "subtitle":       "Upload a leaf image for instant AI-powered disease detection",
        "sidebar_title":  "⚙️ Settings",
        "lang_label":     "Language",
        "model_label":    "AI Model",
        "voice_label":    "🔊 Voice Output",
        "top_k_label":    "Show Top-K Predictions",
        "upload_label":   "📸 Upload Leaf Image",
        "upload_hint":    "Supported formats: JPG, JPEG, PNG",
        "analyze_btn":    "🔍 Analyze Image",
        "analyzing":      "🔬 Analyzing leaf...",
        "result_title":   "🎯 Detection Results",
        "plant_label":    "🌱 Plant",
        "disease_label":  "🦠 Disease",
        "confidence_lbl": "📊 Confidence",
        "severity_label": "⚡ Severity",
        "desc_label":     "📋 Disease Description",
        "treat_label":    "💊 Treatment Recommendations",
        "top_k_title":    "📈 All Predictions",
        "history_tab":    "📈 Training History",
        "about_tab":      "ℹ️ About",
        "no_model_warn":  "⚠️ No trained model found. Please run: python train.py",
        "no_image_info":  "👆 Upload a leaf image on the left to begin analysis.",
        "healthy_msg":    "✅ Your plant is HEALTHY! No disease detected.",
        "disease_msg":    "⚠️ Disease Detected. Follow treatment recommendations below.",
    },
    "mr": {
        "title":          "🌿 स्मार्ट वनस्पती आरोग्य तपासणी प्रणाली",
        "subtitle":       "पानाचा फोटो अपलोड करा आणि तात्काळ रोग निदान मिळवा",
        "sidebar_title":  "⚙️ सेटिंग्ज",
        "lang_label":     "भाषा",
        "model_label":    "AI मॉडेल",
        "voice_label":    "🔊 आवाज आउटपुट",
        "top_k_label":    "Top-K अंदाज दाखवा",
        "upload_label":   "📸 पानाचा फोटो अपलोड करा",
        "upload_hint":    "समर्थित स्वरूप: JPG, JPEG, PNG",
        "analyze_btn":    "🔍 फोटो विश्लेषण करा",
        "analyzing":      "🔬 पान विश्लेषण करत आहे...",
        "result_title":   "🎯 निदान परिणाम",
        "plant_label":    "🌱 वनस्पती",
        "disease_label":  "🦠 रोग",
        "confidence_lbl": "📊 विश्वास",
        "severity_label": "⚡ तीव्रता",
        "desc_label":     "📋 रोगाचे वर्णन",
        "treat_label":    "💊 उपचार शिफारसी",
        "top_k_title":    "📈 सर्व अंदाज",
        "history_tab":    "📈 प्रशिक्षण इतिहास",
        "about_tab":      "ℹ️ माहिती",
        "no_model_warn":  "⚠️ प्रशिक्षित मॉडेल सापडले नाही. कृपया चालवा: python train.py",
        "no_image_info":  "👆 विश्लेषण सुरू करण्यासाठी डाव्या बाजूला पानाचा फोटो अपलोड करा.",
        "healthy_msg":    "✅ तुमची वनस्पती निरोगी आहे! कोणताही रोग आढळला नाही.",
        "disease_msg":    "⚠️ रोग आढळला. खालील उपचार शिफारसी पाळा.",
    },
}


# ── Session State Initialization ─────────────────────────────────────────────
if "result" not in st.session_state:
    st.session_state.result = None
if "info" not in st.session_state:
    st.session_state.info = None
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None


# ── Cached Model Loader ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model_cached(model_path: str):
    """Load and cache the Keras model (avoids reloading on every interaction)."""
    from src.predictor import load_keras_model
    return load_keras_model(model_path)


@st.cache_resource(show_spinner=False)
def load_class_names_cached():
    """Load and cache class names from JSON."""
    from src.predictor import load_class_names
    return load_class_names()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌿 Plant Health AI")
    st.markdown("---")

    # Language toggle
    lang_choice = st.selectbox(
        "🌐 Language / भाषा",
        options=["English", "मराठी"],
        index=0,
    )
    lang = "en" if lang_choice == "English" else "mr"
    L = LANG_STRINGS[lang]

    st.markdown("---")

    # Model selection
    model_options = {}
    if os.path.exists("models/plant_disease_model.h5"):
        model_options["🧠 Custom CNN"] = "models/plant_disease_model.h5"
    if os.path.exists("models/mobilenet_model.h5"):
        model_options["🚀 MobileNetV2"] = "models/mobilenet_model.h5"

    if not model_options:
        model_options["⚠️ No model (demo mode)"] = None

    selected_model_label = st.selectbox(
        L["model_label"],
        options=list(model_options.keys()),
    )
    selected_model_path = model_options[selected_model_label]

    st.markdown("---")

    # Voice output toggle
    voice_enabled = st.toggle(L["voice_label"], value=False)

    # Top-K predictions
    top_k = st.slider(L["top_k_label"], min_value=1, max_value=10, value=3)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.8rem; color:#86efac; line-height:1.8;'>
    <b>📌 Supported Plants:</b><br>
    🍅 Tomato &nbsp; 🥔 Potato<br>
    🌽 Corn &nbsp;&nbsp;&nbsp;&nbsp; 🌶️ Pepper<br>
    🍎 Apple
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#4ade80; text-align:center;'>
    Built with ❤️ for Farmers<br>
    Powered by TensorFlow & Streamlit
    </div>
    """, unsafe_allow_html=True)


# ── Main Content ──────────────────────────────────────────────────────────────

# Header
st.markdown(f"""
<div class="main-header">
    <h1>{L['title']}</h1>
    <p>{L['subtitle']}</p>
</div>
""", unsafe_allow_html=True)

# Tabs
tab_main, tab_history, tab_about = st.tabs([
    "🌿 Detection",
    L["history_tab"],
    L["about_tab"],
])


# ────────────────────────────────────────────────────────────────────────────
# TAB 1: DETECTION
# ────────────────────────────────────────────────────────────────────────────
with tab_main:
    col_upload, col_results = st.columns([1, 1.4], gap="large")

    # ── Left Column: Upload ────────────────────────────────────────────────
    with col_upload:
        st.markdown(f"### {L['upload_label']}")
        st.caption(L["upload_hint"])

        uploaded_file = st.file_uploader(
            label="upload_leaf",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            pil_image = Image.open(uploaded_file).convert("RGB")
            st.session_state.uploaded_image = pil_image

            # Display uploaded image
            st.image(
                pil_image,
                caption=f"📷 {uploaded_file.name}",
                use_container_width=True,
            )

            # Image metadata
            w, h = pil_image.size
            st.markdown(f"""
            <div style='font-size:0.8rem; color:#86efac; margin-top:0.5rem;'>
            📐 {w} × {h} px &nbsp;|&nbsp; 
            📦 {uploaded_file.size // 1024} KB &nbsp;|&nbsp; 
            🎨 RGB
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Analyze button
            analyze_clicked = st.button(L["analyze_btn"], use_container_width=True)

            if analyze_clicked:
                if selected_model_path is None:
                    st.error(L["no_model_warn"])
                else:
                    with st.spinner(L["analyzing"]):
                        try:
                            # Convert PIL image to numpy array for predictor
                            img_array = np.array(pil_image)

                            # Load model and classes
                            model       = load_model_cached(selected_model_path)
                            class_names = load_class_names_cached()

                            # Run prediction
                            from src.predictor import predict_with_keras
                            result = predict_with_keras(model, img_array, class_names)

                            # Get disease info
                            from src.disease_info import get_disease_info
                            info = get_disease_info(result["class_name"], lang=lang)

                            # Store in session state
                            st.session_state.result = result
                            st.session_state.info   = info

                            # Voice output
                            if voice_enabled:
                                from src.utils import speak_result, build_voice_text
                                voice_txt = build_voice_text(
                                    info["plant"], info["disease"],
                                    result["confidence"] * 100, lang=lang,
                                )
                                speak_result(voice_txt)

                        except Exception as exc:
                            st.error(f"❌ Prediction Error: {str(exc)}")
        else:
            # Placeholder when no image uploaded
            st.markdown("""
            <div style="
                border: 2px dashed #166534;
                border-radius: 12px;
                padding: 3rem 2rem;
                text-align: center;
                color: #4ade80;
                background: rgba(19,43,19,0.5);
            ">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🌿</div>
                <div style="font-size: 1.1rem; font-weight: 500;">
                    Upload a leaf photo to begin
                </div>
                <div style="font-size: 0.85rem; color: #86efac; margin-top: 0.5rem;">
                    JPG, JPEG, or PNG format
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Right Column: Results ──────────────────────────────────────────────
    with col_results:
        st.markdown(f"### {L['result_title']}")

        if st.session_state.result is None:
            st.markdown(f"""
            <div style="
                border: 1px solid #166534;
                border-radius: 12px;
                padding: 4rem 2rem;
                text-align: center;
                color: #86efac;
                background: rgba(19,43,19,0.4);
                margin-top: 1rem;
            ">
                <div style="font-size: 3rem; margin-bottom: 1rem;">🔬</div>
                <div style="font-size: 1rem;">{L['no_image_info']}</div>
            </div>
            """, unsafe_allow_html=True)

        else:
            result = st.session_state.result
            info   = st.session_state.info

            # ── Health Status Banner ───────────────────────────────────────
            if result["is_healthy"]:
                st.markdown(f"""
                <div class="result-card" style="text-align:center; padding: 1.2rem;">
                    <div style="font-size:2rem; margin-bottom:0.5rem;">✅</div>
                    <div class="badge-healthy">{L['healthy_msg']}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card" style="text-align:center; padding: 1.2rem;">
                    <div style="font-size:2rem; margin-bottom:0.5rem;">⚠️</div>
                    <div class="badge-diseased">{L['disease_msg']}</div>
                </div>
                """, unsafe_allow_html=True)

            # ── Key Metrics ───────────────────────────────────────────────
            metric_col1, metric_col2, metric_col3 = st.columns(3)

            with metric_col1:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="label">{L['plant_label']}</div>
                    <div class="value" style="font-size:1.3rem;">{info['plant']}</div>
                </div>
                """, unsafe_allow_html=True)

            with metric_col2:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="label">{L['disease_label']}</div>
                    <div class="value" style="font-size:1.1rem; color:#f87171;">
                        {info['disease']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with metric_col3:
                st.markdown(f"""
                <div class="metric-box">
                    <div class="label">{L['confidence_lbl']}</div>
                    <div class="value">{result['confidence_pct']}</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ── Confidence Bar ────────────────────────────────────────────
            conf_pct = result["confidence"] * 100
            bar_color = "danger" if not result["is_healthy"] else ""
            st.markdown(f"""
            <div class="section-label">{L['confidence_lbl']}: {conf_pct:.1f}%</div>
            <div class="conf-bar-container">
                <div class="conf-bar-fill {bar_color}" style="width:{conf_pct}%;"></div>
            </div>
            """, unsafe_allow_html=True)

            # ── Severity Badge ────────────────────────────────────────────
            sev = info["severity"]
            badge_cls = {
                "None": "badge-none",
                "Moderate": "badge-moderate",
                "Severe": "badge-severe",
            }.get(sev, "badge-none")
            sev_emoji = {"None": "🟢", "Moderate": "🟡", "Severe": "🔴"}.get(sev, "⚪")
            st.markdown(f"""
            <div style="margin: 0.75rem 0;">
                <span class="section-label">{L['severity_label']}</span>
                &nbsp;&nbsp;
                <span class="{badge_cls}">{sev_emoji} {sev}</span>
            </div>
            """, unsafe_allow_html=True)

            # ── Disease Description ───────────────────────────────────────
            with st.expander(f"📋 {L['desc_label']}", expanded=True):
                st.markdown(f"""
                <div class="desc-box">{info['description']}</div>
                """, unsafe_allow_html=True)

            # ── Treatment Recommendations ─────────────────────────────────
            with st.expander(f"💊 {L['treat_label']}", expanded=True):
                st.markdown(f"""
                <div class="treatment-box">{info['treatment']}</div>
                """, unsafe_allow_html=True)

            # ── Top-K Probabilities ───────────────────────────────────────
            if top_k > 1:
                with st.expander(f"📊 {L['top_k_title']} (Top {top_k})", expanded=False):
                    for cls_name, prob in result["all_probs"][:top_k]:
                        bar_w = int(prob * 100)
                        emoji = "✅" if "healthy" in cls_name.lower() else "🌿"
                        st.markdown(f"""
                        <div class="prob-row">
                            <span class="prob-name">{emoji} {cls_name.replace('_', ' ')}</span>
                            <div style="flex:2;">
                                <div class="conf-bar-container" style="height:8px;">
                                    <div class="conf-bar-fill" style="width:{bar_w}%;"></div>
                                </div>
                            </div>
                            <span class="prob-pct">{prob*100:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)

            # ── Quick Actions Footer ──────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            act_col1, act_col2 = st.columns(2)
            with act_col1:
                if st.button("🔄 Analyze New Image", use_container_width=True):
                    st.session_state.result = None
                    st.session_state.info   = None
                    st.rerun()
            with act_col2:
                # Download results as text
                report = (
                    f"🌿 PLANT HEALTH REPORT\n"
                    f"{'='*40}\n"
                    f"Plant:      {info['plant']}\n"
                    f"Disease:    {info['disease']}\n"
                    f"Confidence: {result['confidence_pct']}\n"
                    f"Severity:   {info['severity']}\n\n"
                    f"DESCRIPTION:\n{info['description']}\n\n"
                    f"TREATMENT:\n{info['treatment']}\n"
                )
                st.download_button(
                    label="📥 Download Report",
                    data=report,
                    file_name="plant_health_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )


# ────────────────────────────────────────────────────────────────────────────
# TAB 2: TRAINING HISTORY
# ────────────────────────────────────────────────────────────────────────────
with tab_history:
    hist_path = "models/training_history.png"
    if os.path.exists(hist_path):
        st.markdown("### 📈 Model Training History")
        st.image(hist_path, use_container_width=True,
                 caption="Training & Validation Accuracy / Loss over Epochs")
    else:
        st.info(
            "📊 Training history plot will appear here after you run:\n\n"
            "```bash\npython train.py\n```"
        )

    # Model info (if exists)
    mapping_path = "models/class_indices.json"
    if os.path.exists(mapping_path):
        with open(mapping_path) as f:
            class_map = json.load(f)
        st.markdown(f"**Detected Disease Classes:** {len(class_map)}")
        cls_df = {
            "Class Name": list(class_map.keys()),
            "Index": list(class_map.values()),
        }
        st.dataframe(cls_df, use_container_width=True, height=300)


# ────────────────────────────────────────────────────────────────────────────
# TAB 3: ABOUT
# ────────────────────────────────────────────────────────────────────────────
with tab_about:
    st.markdown("""
    <div class="result-card">
    <h3>🌿 About This System</h3>
    <p>
    The <b>Smart Plant Health Detection System</b> uses deep learning to help
    farmers identify plant diseases from leaf photographs, enabling early intervention
    and improved crop yields.
    </p>
    </div>
    """, unsafe_allow_html=True)

    feat_col1, feat_col2 = st.columns(2)

    with feat_col1:
        st.markdown("""
        <div class="result-card">
        <h4>🧠 AI Technology</h4>
        <ul>
            <li>Custom CNN (3 Conv blocks)</li>
            <li>MobileNetV2 Transfer Learning</li>
            <li>TensorFlow / Keras backend</li>
            <li>TFLite for mobile deployment</li>
            <li>PlantVillage dataset (50,000+ images)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    with feat_col2:
        st.markdown("""
        <div class="result-card">
        <h4>✨ Features</h4>
        <ul>
            <li>15 disease classes across 5 plants</li>
            <li>English + Marathi language support</li>
            <li>Text-to-Speech voice output</li>
            <li>Disease severity classification</li>
            <li>Downloadable health reports</li>
            <li>Offline mobile deployment (TFLite)</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="result-card">
    <h4>🚀 Quick Start Guide</h4>
    <ol>
        <li>Place your <b>PlantVillage dataset</b> in the <code>dataset/</code> folder</li>
        <li>Install dependencies: <code>pip install -r requirements.txt</code></li>
        <li>Train the model: <code>python train.py</code></li>
        <li>Launch the app: <code>streamlit run app.py</code></li>
        <li>Upload a leaf image and click <b>Analyze Image</b>!</li>
    </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="result-card">
    <h4>📱 Mobile Deployment</h4>
    <p>
    Convert the trained model to TFLite for Android integration:
    </p>
    <code>python train.py --convert-tflite</code>
    <br><br>
    <p>The quantized <code>.tflite</code> file can be loaded directly into an Android app
    for offline, on-device plant disease detection.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style='text-align:center; color:#4ade80; margin-top:2rem;'>
        🌿 Built for farmers. Powered by AI. Made with ❤️
    </div>
    """, unsafe_allow_html=True)
