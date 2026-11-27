# 🔍 AI-Based Product Image Search System

A beginner-friendly, end-to-end **Computer Vision & AI Product Image Search** web application built with **Python**, **TensorFlow/Keras (MobileNetV2)**, **OpenCV**, **Scikit-learn**, and **Streamlit**.  
It requires **zero model training**—everything runs using pre-trained ImageNet weights and can be set up and demonstrated in under **30 minutes**.

---

## 📌 Project Overview

Modern e-commerce platforms (like Amazon, Flipkart, and Myntra) let shoppers upload a photo of an item to instantly find visually similar products. This project recreates that core visual search pipeline in a clean, modular codebase designed for students, internship demos, and viva presentations.

When a user uploads a product image, the system performs three AI tasks simultaneously:
1. **Image Classification**: Identifies what the product is (e.g., *Running Shoe*, *Backpack*, *Analog Watch*) with a confidence percentage.
2. **Object Detection**: Locates the main product using OpenCV contour/edge segmentation and draws a labeled bounding box around it.
3. **Visual Product Search**: Converts the image into a **1,280-dimensional feature vector** using MobileNetV2 and ranks the **Top 5 most similar products** from the `dataset/` folder using **Cosine Similarity**.

---

## ✨ Features

- **No Training Required**: Uses pre-trained **MobileNetV2** (trained on 1.4M ImageNet images).
- **In-Memory Feature Indexing**: Extracts and caches dataset feature vectors in memory for fast retrieval.
- **Image Classification**: Displays the predicted ImageNet class, confidence percentage, and top-3 predictions.
- **Basic Object Detection**: Automatically detects the primary foreground product with an OpenCV bounding box and class label.
- **Top-5 Similarity Grid**: Ranks matching products with visual similarity percentages (`0% – 100%`).
- **One-Window Comparison**: Renders the query image alongside the Top 5 retrieved matches in a single Matplotlib figure (available both in the Streamlit UI and CLI).
- **Clean Streamlit UI**: Modern two-stage layout with upload button, quick sample selector, and built-in viva notes.

---

## 🛠️ Technologies Used

| Technology | Role in Project |
|---|---|
| **Python 3.x** | Core programming language |
| **TensorFlow / Keras** | Deep learning framework & pre-trained `MobileNetV2` |
| **OpenCV (`cv2`)** | Image resizing, edge/contour object detection, bounding box drawing |
| **NumPy** | Feature vector arrays & L2 normalization |
| **Scikit-learn** | `cosine_similarity` computation |
| **Pillow (`PIL`)** | Reading uploaded images cleanly |
| **Matplotlib** | Combined single-window query + Top 5 visualization |
| **Streamlit** | Clean, interactive web user interface |

---

## 📁 Folder Structure

```text
AI_Product_Image_Search/
│
├── dataset/
│   ├── bag1.jpg
│   ├── bottle1.jpg
│   ├── laptop1.jpg
│   ├── laptop2.jpg
│   ├── shoe1.jpg
│   ├── shoe2.jpg
│   └── watch1.jpg
│
├── image_search.py       # Core AI logic (classification, detection, feature extraction, search)
├── app.py                # Streamlit web UI
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── screenshots/
    ├── workflow_diagram.png
    └── expected_ui_mockup.png
```

---

## ⚙️ Installation Steps

1. **Navigate to the project directory**:
   ```bash
   cd AI_Product_Image_Search
   ```

2. **Create and activate a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## ▶️ How to Run

### Option 1: Launch the Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
Then open the URL printed in your terminal (typically `http://localhost:8501`).

### Option 2: Run the CLI + Matplotlib Single-Window Demo
```bash
python image_search.py
```
Or pass any custom query image path:
```bash
python image_search.py dataset/shoe1.jpg
```

---

## 🔄 Project Workflow

```mermaid
flowchart LR
    A["📂 Dataset Images<br/>(dataset/)"] --> B["🧠 MobileNetV2<br/>(include_top=False)"]
    B --> C["💾 In-Memory<br/>Feature Vectors (1280-D)"]

    D["📤 User Query Image"] --> E["🏷️ Image Classification<br/>(MobileNetV2 Top Head)"]
    D --> F["📦 Object Detection<br/>(OpenCV Contours + Box)"]
    D --> G["🧠 Query Feature Vector<br/>(1280-D)"]

    C --> H["📐 Cosine Similarity<br/>(Scikit-learn)"]
    G --> H
    H --> I["🖼️ Top 5 Similar Products<br/>+ Similarity % in UI"]
```

![Project Workflow Diagram](screenshots/workflow_diagram.png)

---

## 🧠 Core AI Concepts Explained (Viva & Review Guide)

1. **What is Machine Learning?**  
   Instead of writing manual `if-else` rules to recognize shoes or watches, ML algorithms learn visual patterns directly from examples.
2. **How Do Convolutional Neural Networks (MobileNetV2) Work?**  
   A CNN passes an image (`224 × 224 × 3`) through stacked convolutional filters: early layers detect edges and colors, middle layers detect textures and parts, and deeper layers capture object semantics. Removing the final classification layer (`include_top=False, pooling="avg"`) gives a compact **1,280-number feature embedding** describing what the product looks like.
3. **What is Image Classification?**  
   Keeping MobileNetV2's final 1,000-neuron ImageNet layer outputs probabilities for 1,000 everyday categories, giving us the predicted class and confidence score.
4. **How Does Basic Object Detection Work Here?**  
   OpenCV applies Gaussian blur, adaptive thresholding, and Canny edge detection to locate the largest foreground contour (the main product), draws a bounding box around it, and labels the cropped region with MobileNetV2.
5. **Why Cosine Similarity for Product Search?**  
   Cosine similarity measures the cosine of the angle between two 1,280-D vectors (`1.0` = identical direction/appearance, `0.0` = unrelated). Comparing angles is fast, scale-invariant, and ideal for image embeddings.

---

## 📸 Screenshots

### Expected Web Application Output
![Expected Streamlit UI Mockup](screenshots/expected_ui_mockup.png)

---

## 🚀 Future Improvements

- **Vector Database Integration**: Replace in-memory NumPy arrays with **FAISS**, **ChromaDB**, or **Milvus** to scale to millions of products.
- **Deep Learning Object Detection**: Upgrade contour localization to **YOLOv8** or **Faster R-CNN** for multi-product detection in cluttered scenes.
- **Fine-Tuning / Metric Learning**: Fine-tune MobileNetV2 on a custom fashion or retail catalog using Triplet Loss for even tighter brand/style matching.
- **Category & Price Filtering**: Combine visual similarity with metadata filters (brand, price range, color).
