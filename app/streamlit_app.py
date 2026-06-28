import io
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.model import predict, generate_gradcam_overlay

st.set_page_config(page_title="Casting Defect Detection", page_icon="🔧", layout="wide")

st.title("🔧 Casting Defect Detection")
st.caption("Automated visual quality inspection for submersible pump impeller castings")

tab1, tab2 = st.tabs(["🔍 Inspect a Casting", "📊 Model Performance"])

# ---------------------------------------------------------------------------
# TAB 1 — Upload and detect
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Upload a casting image")
    uploaded = st.file_uploader(
        "Choose a casting image (JPEG/PNG)", type=["jpg", "jpeg", "png"]
    )

    if uploaded is not None:
        image = Image.open(uploaded)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Uploaded casting**")
            st.image(image, use_container_width=True)

        with col2:
            st.markdown("**Result**")
            with st.spinner("Analysing..."):
                result = predict(image)

            label = result["prediction"]
            defect_prob = result["defect_probability"]

            if label == "def_front":
                st.error(f"### ❌ DEFECTIVE")
            else:
                st.success(f"### ✅ OK")

            st.metric("Defect probability", f"{defect_prob * 100:.2f}%")
            st.progress(defect_prob)
            st.caption(
                "Note: deep networks are often over-confident; this probability "
                "is indicative, not a calibrated reliability estimate."
            )

        st.divider()
        st.markdown("**Grad-CAM — where the model looked for defect evidence**")
        with st.spinner("Generating heatmap..."):
            overlay_bytes = generate_gradcam_overlay(image)
        st.image(overlay_bytes, width=400)
        st.caption(
            "Hot regions = where the model found defect evidence. On defective "
            "parts this concentrates on the casting's machined surfaces; on good "
            "parts the response is weak and scattered."
        )

# ---------------------------------------------------------------------------
# TAB 2 — Model performance / comparison
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Three approaches, compared")
    st.markdown(
        "I solved this problem three ways to study the trade-offs between a "
        "custom model and transfer learning."
    )

    st.markdown(
        """
| Metric | From-scratch CNN | Frozen ResNet50 | Fine-tuned ResNet50 |
|---|---|---|---|
| Approach | Custom architecture | Feature extraction | Feature extraction + fine-tuning |
| Test accuracy | 99.86% | 98.88% | 99.86% |
| Defect recall | **100%** (0 missed) | 99.12% (4 missed) | 99.78% (1 missed) |
| False negatives | 0 | 4 | 1 |
| False positives | 1 | 4 | 0 |
| Trainable params | ~16.8M | ~4,098 | ~15.0M |
| Epochs | 10 | 5 | 5 (+5 head) |
"""
    )

    st.info(
        "**Why defect recall, not accuracy?** In quality inspection a false "
        "negative (shipping a defective part) is far more costly than a false "
        "positive (re-inspecting a good part). The from-scratch CNN's error "
        "profile — zero missed defects — is the safest for a production line."
    )

    st.markdown("**Key takeaway**")
    st.markdown(
        "Transfer learning isn't automatically better. With enough data on an "
        "easy visual domain, a custom CNN matched a fine-tuned ResNet50. "
        "Transfer learning wins in the low-data regime and when the target "
        "domain resembles ImageNet — neither was fully the case here."
    )