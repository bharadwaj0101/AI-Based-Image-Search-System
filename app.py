"""
app.py
======
Clean & Modern Streamlit Web Interface for the AI-Based Product Image Search System.

Run with:
    streamlit run app.py
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from image_search import (
    build_feature_index,
    classify_image,
    create_results_figure,
    detect_main_object,
    load_models,
    search_similar_products,
)

# Paths
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Page configuration
st.set_page_config(
    page_title="AI Product Image Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for a clean, modern card layout
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    .result-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem;
        text-align: center;
    }
    .score-badge {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.85rem;
        margin-top: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading pre-trained MobileNetV2 models...")
def get_cached_models():
    """Load MobileNetV2 once and cache it across user interactions."""
    return load_models()


@st.cache_resource(show_spinner="Extracting feature vectors from dataset images...")
def get_cached_index(_feature_model, dataset_dir: str):
    """Extract and store all dataset feature vectors in memory."""
    return build_feature_index(dataset_dir, _feature_model)


def render_sidebar(dataset_count: int) -> Optional[Path]:
    """Render sidebar controls, dataset stats, and beginner AI viva notes."""
    st.sidebar.header("📦 Dataset & Settings")
    st.sidebar.success(f"**{dataset_count}** product images indexed in memory")

    if st.sidebar.button("🔄 Refresh Dataset Index", use_container_width=True):
        st.cache_resource.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.subheader("⚡ Quick Test (Sample Query)")
    sample_files = sorted(
        p for p in DATASET_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ) if DATASET_DIR.exists() else []

    selected_sample: Optional[Path] = None
    if sample_files:
        sample_names = ["-- Choose a sample image --"] + [p.name for p in sample_files]
        choice = st.sidebar.selectbox("Try with a sample product:", sample_names)
        if choice != "-- Choose a sample image --":
            selected_sample = DATASET_DIR / choice

    st.sidebar.markdown("---")
    with st.sidebar.expander("🎓 AI Concepts (Viva Guide)", expanded=False):
        st.markdown(
            """
            1. **Machine Learning**: Computers learn patterns from data instead of hard-coded rules.
            2. **CNN (MobileNetV2)**: Extracts visual features (edges → shapes → object parts) into a **1,280-D vector**.
            3. **Image Classification**: Maps features to 1,000 ImageNet classes with a confidence score.
            4. **Object Detection**: OpenCV finds the main product contour & bounding box; MobileNetV2 labels it.
            5. **Cosine Similarity**: Measures the angle between query and dataset vectors (`100%` = identical).
            """
        )

    return selected_sample


def main() -> None:
    """Main Streamlit application entry point."""
    st.markdown(
        """
        <div class="main-header">
            <h1>🔍 AI-Based Product Image Search System</h1>
            <p>Pre-trained MobileNetV2 (ImageNet) + OpenCV Object Detection + Cosine Similarity Search</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Load models & build in-memory feature index
    try:
        classifier_model, feature_model = get_cached_models()
        feature_index = get_cached_index(feature_model, str(DATASET_DIR))
    except Exception as exc:
        st.error(f"Initialization error: {exc}")
        st.info(
            "Make sure the `dataset/` folder exists and contains product images "
            "(`.jpg`, `.jpeg`, `.png`)."
        )
        st.stop()

    selected_sample = render_sidebar(len(feature_index["paths"]))

    # 2. Upload query image section
    st.subheader("1. Upload a Product Image")
    uploaded_file = st.file_uploader(
        "Upload a product photo (JPG, PNG, WEBP) or pick a sample from the sidebar",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    query_image: Optional[Image.Image] = None
    query_name = ""

    if uploaded_file is not None:
        query_image = Image.open(uploaded_file).convert("RGB")
        query_name = uploaded_file.name
    elif selected_sample is not None:
        query_image = Image.open(selected_sample).convert("RGB")
        query_name = selected_sample.name

    if query_image is None:
        st.info("👆 Upload a product image above or select a sample product from the left sidebar to begin.")
        # Show available catalog preview
        st.subheader("📂 Indexed Product Catalog Preview")
        preview_paths = feature_index["paths"][:10]
        cols = st.columns(5)
        for idx, path in enumerate(preview_paths):
            with cols[idx % 5]:
                st.image(str(path), caption=path.name, use_container_width=True)
        return

    # 3. Run AI pipeline: Classification, Object Detection, and Image Search
    with st.spinner("Analyzing image with MobileNetV2 & OpenCV..."):
        predictions = classify_image(query_image, classifier_model, top_k=3)
        top_pred = predictions[0]
        detection = detect_main_object(query_image, classifier_model)
        similar_products = search_similar_products(
            query_image, feature_model, feature_index, top_k=5
        )

    # 4. Display Uploaded Image, Classification, and Object Detection
    st.markdown("---")
    st.subheader("2. AI Analysis: Classification & Object Detection")
    col_preview, col_detect, col_metrics = st.columns([1.1, 1.1, 1.0])

    with col_preview:
        st.markdown("**Uploaded Query Image**")
        st.image(query_image, caption=query_name, use_container_width=True)

    with col_detect:
        st.markdown("**Detected Main Object (OpenCV + MobileNetV2)**")
        st.image(
            detection["annotated_image"],
            caption=f"Bounding Box: {detection['bbox']}",
            use_container_width=True,
        )

    with col_metrics:
        st.markdown("**Image Classification Result**")
        st.metric(
            label="Predicted Product Class",
            value=str(top_pred["label"]),
        )
        st.metric(
            label="Confidence Score",
            value=f"{top_pred['confidence']:.2f}%",
        )
        st.progress(min(100, int(round(float(top_pred["confidence"])))))

        with st.expander("See Top-3 Class Predictions"):
            for rank, pred in enumerate(predictions, start=1):
                st.write(f"**{rank}. {pred['label']}** — {pred['confidence']:.2f}%")

    # 5. Display Top 5 Similar Products in a Grid
    st.markdown("---")
    st.subheader("3. Top 5 Visually Similar Products (Cosine Similarity)")

    grid_cols = st.columns(len(similar_products))
    for idx, item in enumerate(similar_products):
        with grid_cols[idx]:
            st.image(str(item["path"]), use_container_width=True)
            st.markdown(
                f"""
                <div class="result-card">
                    <div><strong>#{idx + 1} · {item['filename']}</strong></div>
                    <div class="score-badge">{item['similarity']:.1f}% Match</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(100, int(round(float(item["similarity"])))))

    # 6. Combined One-Window Comparison View (Matplotlib)
    with st.expander("🖼️ View Query & Top 5 Results in One Combined Window", expanded=False):
        fig = create_results_figure(
            query_image,
            similar_products,
            query_label=f"{top_pred['label']} ({top_pred['confidence']:.1f}%)",
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


if __name__ == "__main__":
    main()
