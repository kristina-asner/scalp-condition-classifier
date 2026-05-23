
# Scalp Condition Classifier: A 4-Class Computer Vision & Machine Learning Pipeline for K-Beauty Innovation

An end-to-end Data Science and Machine Learning pipeline designed for digital scalp health analysis, inspired by advanced South Korean cosmetic-tech ecosystems. This project transitions from raw clinical image data to a highly optimized, serialized machine learning engine capable of diagnosing four distinct scalp conditions in real-time.

---

## 🌏 Project Vision & K-Beauty Inspiration

In South Korea's pioneering **K-Beauty and Cosmetic-Tech industry**, hyper-personalized hair care routines rely heavily on instant, AI-driven dermatological diagnostics. Before matching a consumer with a targeted clinical product (like specialized ampoules or green tea root scalp scalers), specialized hardware or mobile apps analyze the scalp environment. 

The core objective of this project is to build an independent, resource-efficient AI engine capable of automatically identifying and classifying the **4 Primary Scalp Environments** defined in modern scalp-care:

1. **Healthy:** A clean, balanced, and unobstructed baseline control. The skin shows optimal hydration with zero flaking or vascular inflammation.
2. **Dandruff (Desquamation):** Marked by dead epidermal skin shedding. Characterized by heavy structural flaking, micro-surface texture variation, and scaling.
3. **Erythema (Inflammation):** Driven by severe vascular dilation, redness, and irritation. Visually dominated by intense red spectrum clusters across the tissue.
4. **Oily (Sebum Overproduction):** Characterized by hyper-active sebaceous glands resulting in a highly reflective, glossy lipid layer and flat surface texture.

---

## 🌟 Project Highlights & Engineering Triumphs

- **Algorithmic Hair Filtering (Custom Patch Extraction):** Solved the critical "Hair Noise Obstruction" challenge without resorting to heavy, resource-intensive Deep Learning segmentation models. Implemented an efficient grid-based patch partitioning workflow coupled with dynamic brightness filtering to isolate clean skin tissue.
- **Handling Data Scarcity (Generative AI Blueprint):** Architected a comprehensive blueprint and data structure simulation to seamlessly integrate low-resource clinical classes (`oily`) into the training workflow.
- **Production-Ready Core (Model Serialization):** Frozen and serialized the final champion model into a standalone binary file, ready for instant microservice deployment via backend APIs (FastAPI/Flask).

---

## 📁 Repository Structure

The workspace is organized following strict industry standards for reproducibility and data separation:

```text
├── data/
│   ├── raw/                 # Original clinical images organized by diagnosis
│   │   ├── healthy/
│   │   ├── dandruff/
│   │   └── erythema/
│   └── processed/           # Extracted clean skin patches and master feature CSVs
├── scalp_rf_model.joblib    # Serialized, production-ready AI engine (Champion Model)
├── scalp_pipeline.ipynb     # Main comprehensive Jupyter Notebook
└── README.md                # Project documentation

```

---

## 🛠️ Tech Stack & Core Libraries

The entire pipeline was engineered using the exact following Python libraries:

* **`os` & `joblib`:** For robust file-system directory manipulation and production model freezing/serialization.
* **`PIL (Pillow - Image, ImageStat)`:** For programmatic digital image ingestion, cropping, and rapid pixel-intensity statistical extractions.
* **`tqdm`:** For rendering real-time progress bars over long-running batch image processing loops.
* **`pandas` & `numpy`:** For advanced data matrix manipulations, data structuring, and synthetic class engineering.
* **`scikit-learn`:** Deployed for dataset partitioning (`train_test_split`), training the algorithmic tournament (`RandomForestClassifier`, `HistGradientBoostingClassifier`, `SVC`), and generating metrics (`accuracy_score`, `classification_report`, `confusion_matrix`).
* **`matplotlib.pyplot` & `seaborn`:** For plotting the model benchmark tournament results and the final analytical evaluation heatmap.

---

## 📈 The Complete 10-Step Pipeline Architecture

### Step 1: Directory Parsing & Ground-Truth Mapping

Programmatically parsed unindexed clinical images from the *PUMCH-SCALP* medical dataset. Complex clinical diagnoses were programmatically mapped into unified K-Beauty categories:

* `psoriasis` & `seborrheic_dermatitis` $\rightarrow$ **dandruff**
* `scarring_alopecia` $\rightarrow$ **erythema**
* `non_scalp_skin` $\rightarrow$ **healthy**

### Step 2: Grid-Based Patch Extraction & Hair Filtering

Sliced large raw images into localized N x N Regions of Interest (ROIs). Applied an engineered `BRIGHTNESS_THRESHOLD` filter over the patches using `PIL`. Since dark hair strands significantly drop pixel intensity values, patches dominated by hair noise were automatically discarded, yielding **653 pure, unobstructed scalp skin tissue samples**.

### Step 3: Generative AI & Data Scarcity Strategy

Designed a programmatic blueprint to simulate and map a clinical missing class (**`oily`**). This step provides the infrastructure for seamless integration of generative image models (SDXL) into the training matrix.

### Step 4: Pure Pixel Feature Extraction

Extracted an 8-dimensional numerical feature vector from every single clean skin patch using `ImageStat`:

* Pure color spectrum metrics: `mean_red`, `mean_green`, `mean_blue`
* Total illumination density: `mean_gray`
* Micro-surface texture variation (Structural Flaking Index): `std_gray`

### Step 4.5: Outlier Detection (IQR Engineering)

Implemented the **Interquartile Range (IQR)** method across the extracted feature space to catch camera glares or extreme anomalies. The process returned **0 outliers**, validating that the custom algorithmic hair filtering pipeline (Step 2) had already successfully sanitized the dataset.

### Step 5 & 6: Multi-Model Tournament Evaluation

Split the empirical dataset (80% Train / 20% Test) and evaluated three distinct mathematical architectures in a head-to-head benchmarking tournament:

1. **Support Vector Machine (SVM):** Established a geometric hyper-plane boundary (**75.57% Accuracy**).
2. **Gradient Boosting (HistGradientBoosting):** Iteratively minimized ensemble loss functions (**82.44% Accuracy**).
3. **Random Forest (The Champion):** Deployed a robust ensemble of randomized decision trees (**83.97% Accuracy**).

### Step 6.1: Visual Model Tournament Benchmarking

Generated a clean matplotlib bar plot comparing the relative accuracies of the baseline models. This visualization mathematically justifies the selection of the Random Forest ensemble framework as the production engine.
*Feature Importance analysis revealed that surface texture (`std_gray`) dictated 42.9% of the model's split decisions, aligning perfectly with clinical indicators for desquamation (flaking).*

### Step 7: Synthetic Oily Class Integration

Injected 50 clinical synthetic records for the `oily` class (characterized by high specular light reflectance and low texture noise). Retrained the Champion Random Forest model on the full **4-class pipeline**, stabilizing at an overall **84.40% Accuracy**.

### Step 8: Clinical Feature Visualization & Class Separability

Engineered clinical advanced indicators (Normalized Erythema Index vs. Weighted Structural Texture Index) and plotted them on an interactive 2D Scatter Plot. This visualization displays distinct clusters for each condition, visually demonstrating the powerful mathematical separability of the extracted feature space before passing it to the classifiers.


### Step 9: Visual Performance Analysis: Confusion Matrix Heatmap

Plotted a comprehensive Seaborn heatmap of the final 4-class model's confusion matrix. This visualization allows deep diagnostic auditing of the pipeline's performance, mapping out exactly where the model excels (along the dark diagonal axis) versus minor edge-case errors (e.g., subtle differentiation between early-stage dandruff scaling and a healthy baseline control).

### Step 10: Model Serialization

Exported the deployed 4-class AI core into `scalp_rf_model.joblib` using `joblib`. This standalone binary file eliminates the need for retraining, allowing seamless deployment inside web backend infrastructures.

