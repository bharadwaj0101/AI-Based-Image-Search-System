"""
image_search.py
===============
Core AI Engine for the AI-Based Product Image Search System.

This beginner-friendly module demonstrates four key AI / Computer Vision concepts
using pre-trained models (no custom training required):

1. Neural Networks & Feature Extraction (Transfer Learning):
   Uses MobileNetV2 (a lightweight Convolutional Neural Network pre-trained on
   ImageNet's 1.4 million images) with its final classification layer removed
   to convert any product photo into a 1,280-number feature vector (embedding).

2. Image Classification:
   Uses the full MobileNetV2 model to predict what object is in the image and
   how confident the model is.

3. Basic Object Detection:
   Uses OpenCV edge/contour segmentation to locate the main product with a
   bounding box, then classifies the cropped region with MobileNetV2.

4. Product Image Search (Cosine Similarity):
   Compares the query image's feature vector against all dataset product vectors
   using Cosine Similarity and returns the Top 5 closest matches.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    decode_predictions,
    preprocess_input,
)

# MobileNetV2 expects 224x224 RGB images
IMAGE_SIZE: Tuple[int, int] = (224, 224)
SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def load_models() -> Tuple[MobileNetV2, MobileNetV2]:
    """Load pre-trained MobileNetV2 models for classification and feature extraction.

    Returns:
        (classifier_model, feature_model):
            - classifier_model: Full MobileNetV2 with ImageNet 1000-class head.
            - feature_model: MobileNetV2 without the top head (`include_top=False`),
              using Global Average Pooling to output a 1,280-D feature vector.
    """
    classifier_model = MobileNetV2(weights="imagenet")
    feature_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg",
    )
    return classifier_model, feature_model


def load_rgb_image(image_input: ImageInput) -> np.ndarray:
    """Load an image from a file path, PIL Image, or NumPy array as an RGB uint8 array."""
    if isinstance(image_input, (str, Path)):
        with Image.open(image_input) as img:
            return np.array(img.convert("RGB"))

    if isinstance(image_input, Image.Image):
        return np.array(image_input.convert("RGB"))

    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        if image_input.shape[2] == 4:
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        return image_input.copy()

    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def preprocess_for_mobilenet(image_input: ImageInput) -> Tuple[np.ndarray, np.ndarray]:
    """Resize and normalize an image for MobileNetV2 inference.

    Returns:
        (rgb_original, model_input_batch):
            - rgb_original: Original image as uint8 RGB array.
            - model_input_batch: Float32 array of shape (1, 224, 224, 3) scaled to [-1, 1].
    """
    rgb_original = load_rgb_image(image_input)
    resized = cv2.resize(rgb_original, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    preprocessed = preprocess_input(batch)
    return rgb_original, preprocessed


def extract_features(image_input: ImageInput, feature_model: MobileNetV2) -> np.ndarray:
    """Extract an L2-normalized 1,280-D feature vector from a product image."""
    _, preprocessed = preprocess_for_mobilenet(image_input)
    features = feature_model.predict(preprocessed, verbose=0)[0]

    # L2 normalization keeps feature vectors on a unit sphere for stable similarity
    norm = np.linalg.norm(features)
    if norm > 0:
        features = features / norm
    return features


def build_feature_index(
    dataset_dir: Union[str, Path],
    feature_model: MobileNetV2,
) -> Dict[str, Union[List[Path], np.ndarray]]:
    """Load all dataset images and store their feature vectors in memory.

    Args:
        dataset_dir: Path to the folder containing sample product images.
        feature_model: Pre-trained MobileNetV2 feature extractor.

    Returns:
        Dictionary with:
            - "paths": List of Path objects for each valid dataset image.
            - "features": 2D NumPy array of shape (num_images, 1280).
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    image_paths = sorted(
        p for p in dataset_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(
            f"No supported images found in '{dataset_path}'. "
            f"Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    vectors: List[np.ndarray] = []
    valid_paths: List[Path] = []
    for img_path in image_paths:
        try:
            vec = extract_features(img_path, feature_model)
            vectors.append(vec)
            valid_paths.append(img_path)
        except Exception as exc:
            print(f"[Warning] Skipping unreadable image '{img_path.name}': {exc}")

    if not valid_paths:
        raise ValueError("All images in the dataset failed to load.")

    return {
        "paths": valid_paths,
        "features": np.vstack(vectors),
    }


def format_imagenet_label(raw_label: str) -> str:
    """Convert an ImageNet class name like 'running_shoe' into 'Running Shoe'."""
    return raw_label.replace("_", " ").title()


def classify_image(
    image_input: ImageInput,
    classifier_model: MobileNetV2,
    top_k: int = 3,
) -> List[Dict[str, Union[str, float]]]:
    """Classify an image using pre-trained MobileNetV2 (ImageNet weights).

    Returns:
        List of top-k predictions sorted by confidence descending, each containing:
            - "class_id": ImageNet WordNet ID
            - "raw_label": Original snake_case label
            - "label": Human-readable title-cased label
            - "confidence": Confidence percentage (0.0 to 100.0)
    """
    _, preprocessed = preprocess_for_mobilenet(image_input)
    predictions = classifier_model.predict(preprocessed, verbose=0)
    decoded = decode_predictions(predictions, top=top_k)[0]

    return [
        {
            "class_id": class_id,
            "raw_label": raw_label,
            "label": format_imagenet_label(raw_label),
            "confidence": round(float(score) * 100.0, 2),
        }
        for class_id, raw_label, score in decoded
    ]


def _find_main_object_bbox(rgb_image: np.ndarray) -> Tuple[int, int, int, int]:
    """Locate the primary foreground product bounding box using OpenCV contours.

    Combines adaptive background thresholding and Canny edge detection so it works
    for both light and dark products on studio or moderately textured backgrounds.
    """
    height, width = rgb_image.shape[:2]
    total_area = float(height * width)

    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Estimate whether the image border is mostly bright (studio white background)
    border_pixels = np.concatenate([
        blurred[0, :],
        blurred[-1, :],
        blurred[:, 0],
        blurred[:, -1],
    ])
    if float(np.median(border_pixels)) > 127.0:
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, thresh = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    # Combine threshold mask with Canny edges to handle low-contrast product edges
    edges = cv2.Canny(blurred, 40, 140)
    combined = cv2.bitwise_or(thresh, edges)

    # Close small gaps inside the product silhouette
    kernel_size = max(5, int(min(height, width) * 0.03) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    best_bbox: Optional[Tuple[int, int, int, int]] = None
    best_area = 0.0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box_area = float(w * h)
        area_ratio = box_area / total_area
        # Ignore tiny noise (<3%) and full-frame background borders (>95%)
        if 0.03 <= area_ratio <= 0.95 and box_area > best_area:
            best_area = box_area
            best_bbox = (x, y, w, h)

    if best_bbox is not None:
        return best_bbox

    # Fallback: centered bounding box covering 80% of the frame
    pad_x = max(1, int(width * 0.10))
    pad_y = max(1, int(height * 0.10))
    return (pad_x, pad_y, max(1, width - 2 * pad_x), max(1, height - 2 * pad_y))


def detect_main_object(
    image_input: ImageInput,
    classifier_model: MobileNetV2,
) -> Dict[str, Union[np.ndarray, Tuple[int, int, int, int], str, float]]:
    """Detect the main product in an image, draw a bounding box, and label it.

    Returns:
        Dictionary containing:
            - "annotated_image": RGB NumPy image with bounding box & label drawn
            - "bbox": (x, y, w, h) coordinates
            - "label": Predicted class label for the detected object
            - "confidence": Classification confidence percentage
    """
    rgb_image = load_rgb_image(image_input)
    x, y, w, h = _find_main_object_bbox(rgb_image)

    # Crop detected object region and classify it with MobileNetV2
    crop = rgb_image[y : y + h, x : x + w]
    if crop.size == 0:
        crop = rgb_image

    top_prediction = classify_image(crop, classifier_model, top_k=1)[0]
    label = str(top_prediction["label"])
    confidence = float(top_prediction["confidence"])

    # Draw bounding box and label banner on a copy of the image
    annotated = rgb_image.copy()
    box_color = (16, 185, 129)  # Crisp emerald green in RGB
    thickness = max(2, int(min(rgb_image.shape[:2]) * 0.008))
    cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, thickness)

    tag_text = f"{label}: {confidence:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(rgb_image.shape[:2]) / 650.0)
    text_thickness = max(1, int(font_scale * 2))
    (text_w, text_h), baseline = cv2.getTextSize(
        tag_text, font, font_scale, text_thickness
    )

    # Place label above the box if space permits, otherwise inside the top-left
    label_y = y - 8 if y - text_h - 14 >= 0 else y + text_h + 10
    bg_top = max(0, label_y - text_h - 6)
    bg_bottom = min(rgb_image.shape[0], label_y + baseline + 4)
    bg_right = min(rgb_image.shape[1], x + text_w + 12)

    cv2.rectangle(annotated, (x, bg_top), (bg_right, bg_bottom), box_color, -1)
    cv2.putText(
        annotated,
        tag_text,
        (x + 6, label_y),
        font,
        font_scale,
        (255, 255, 255),
        text_thickness,
        cv2.LINE_AA,
    )

    return {
        "annotated_image": annotated,
        "bbox": (x, y, w, h),
        "label": label,
        "confidence": confidence,
    }


def search_similar_products(
    query_image: ImageInput,
    feature_model: MobileNetV2,
    index: Dict[str, Union[List[Path], np.ndarray]],
    top_k: int = 5,
) -> List[Dict[str, Union[Path, str, float]]]:
    """Find the top-k most visually similar products using Cosine Similarity.

    Cosine similarity measures the cosine of the angle between two feature vectors
    (ranging from -1 to 1; 1 means identical visual features).
    """
    query_features = extract_features(query_image, feature_model).reshape(1, -1)
    dataset_features = index["features"]
    dataset_paths: List[Path] = index["paths"]  # type: ignore[assignment]

    similarities = cosine_similarity(query_features, dataset_features)[0]
    sorted_indices = np.argsort(similarities)[::-1][: min(top_k, len(dataset_paths))]

    results: List[Dict[str, Union[Path, str, float]]] = []
    for idx in sorted_indices:
        raw_score = float(similarities[idx])
        similarity_pct = round(max(0.0, min(100.0, raw_score * 100.0)), 2)
        path = dataset_paths[int(idx)]
        results.append(
            {
                "path": path,
                "filename": path.name,
                "similarity": similarity_pct,
            }
        )
    return results


def create_results_figure(
    query_image: ImageInput,
    results: List[Dict[str, Union[Path, str, float]]],
    query_label: str = "Query Image",
) -> plt.Figure:
    """Create a single Matplotlib figure displaying the query image and Top 5 matches."""
    total_panels = 1 + len(results)
    fig, axes = plt.subplots(1, total_panels, figsize=(3.2 * total_panels, 4.0))
    if total_panels == 1:
        axes = [axes]

    query_rgb = load_rgb_image(query_image)
    axes[0].imshow(query_rgb)
    axes[0].set_title(f"QUERY\n{query_label}", fontsize=10, fontweight="bold", color="#1E3A8A")
    axes[0].axis("off")

    for i, item in enumerate(results, start=1):
        result_rgb = load_rgb_image(item["path"])  # type: ignore[arg-type]
        axes[i].imshow(result_rgb)
        axes[i].set_title(
            f"#{i}: {item['filename']}\n{item['similarity']:.1f}% Match",
            fontsize=9.5,
            fontweight="bold",
            color="#065F46",
        )
        axes[i].axis("off")

    fig.suptitle(
        "AI Product Image Search — Query & Top Similar Products",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    return fig


def display_results_window(
    query_image: ImageInput,
    results: List[Dict[str, Union[Path, str, float]]],
    query_label: str = "Query Image",
) -> None:
    """Display the query image and retrieved similar products in one Matplotlib window."""
    create_results_figure(query_image, results, query_label=query_label)
    plt.show()


if __name__ == "__main__":
    import sys

    project_root = Path(__file__).resolve().parent
    dataset_folder = project_root / "dataset"

    print("Loading pre-trained MobileNetV2 models...")
    classifier, feat_extractor = load_models()

    print(f"Indexing product images from: {dataset_folder}")
    feature_index = build_feature_index(dataset_folder, feat_extractor)
    print(f"Indexed {len(feature_index['paths'])} products in memory.")

    # Use CLI argument if provided, otherwise pick the first dataset image as a demo
    query_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else feature_index["paths"][0]
    )
    print(f"\nRunning search for query image: {query_path}")

    preds = classify_image(query_path, classifier, top_k=3)
    top_pred = preds[0]
    print(
        f"Predicted Class: {top_pred['label']} "
        f"({top_pred['confidence']:.2f}% confidence)"
    )

    detection = detect_main_object(query_path, classifier)
    print(
        f"Detected Object Box: {detection['bbox']} -> "
        f"{detection['label']} ({detection['confidence']:.2f}%)"
    )

    top_matches = search_similar_products(
        query_path, feat_extractor, feature_index, top_k=5
    )
    print("\nTop 5 Similar Products:")
    for rank, match in enumerate(top_matches, start=1):
        print(f"  {rank}. {match['filename']} — {match['similarity']:.2f}% similarity")

    display_results_window(
        query_path,
        top_matches,
        query_label=f"{top_pred['label']} ({top_pred['confidence']:.1f}%)",
    )
