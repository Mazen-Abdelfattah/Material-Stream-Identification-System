# Material Stream Identification System 🔍

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.5+-green.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-yellow.svg)

An automated machine learning system for classifying waste materials into recyclable categories using computer vision and traditional ML classifiers.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Technical Details](#technical-details)
- [Results](#results)

---

## 🎯 Overview

This project implements an **Automated Material Stream Identification (MSI) System** that classifies post-consumer waste into 7 categories:

| ID | Class | Description |
|----|-------|-------------|
| 0 | **Glass** | Bottles, jars, glass containers |
| 1 | **Paper** | Newspapers, office paper, documents |
| 2 | **Cardboard** | Boxes, packaging materials |
| 3 | **Plastic** | Bottles, containers, plastic film |
| 4 | **Metal** | Aluminum cans, steel items |
| 5 | **Trash** | Non-recyclable waste |
| 6 | **Unknown** | Out-of-distribution items |

### Key Goals
✅ Achieve >85% validation accuracy across primary classes  
✅ Implement robust rejection mechanism for unknown objects  
✅ Deploy real-time classification system via webcam  
✅ Handle class imbalance through augmentation and weighting

---

## ✨ Features

- **Advanced Data Augmentation**: 10 transformation techniques including rotation, perspective transform, color jitter, and more
- **Transfer Learning**: MobileNetV2-based feature extraction (1,280-dimensional vectors)
- **Dual Classifier Approach**: K-NN and SVM with hyperparameter optimization
- **Class Imbalance Handling**: Balanced augmentation + class weighting
- **Rejection Mechanism**: Probability-based confidence thresholding for unknown objects
- **Real-Time Deployment**: Live webcam classification with confidence visualization
- **Model Persistence**: Cached features and saved models for fast iterations

---

## 📊 Dataset

### Original Dataset
```
dataset/
├── cardboard/    259 images
├── glass/        400 images
├── metal/        328 images
├── paper/        476 images
├── plastic/      386 images
└── trash/        110 images
Total: 1,959 images
```

### Augmented Dataset (Balanced)
```
augmented_dataset/
├── cardboard/    3,705 images
├── glass/        3,850 images
├── metal/        3,780 images
├── paper/        4,041 images
├── plastic/      3,630 images
└── trash/        3,710 images
Total: 22,716 images
```

**Class Distribution**: All classes balanced to ~16-17% representation

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- Webcam (for real-time classification)
- 4GB+ RAM recommended
- 2GB+ free disk space

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/material-classification.git
cd material-classification
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install opencv-python numpy scikit-image scikit-learn tensorflow keras joblib
```

Or using requirements.txt:
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import cv2, numpy, sklearn, tensorflow; print('All packages installed successfully!')"
```

---

## 📁 Project Structure

```
project/
│
├── dataset/                      # Original images (1,959 images)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
│
├── augmented_dataset/            # Generated augmented images (22,716 images)
│   └── [same structure as dataset/]
│
├── Augmentation.py               # Data augmentation pipeline
├── extractFeatures.py            # Manual feature extraction (HOG+LBP+Color)
├── tmpextraction.py              # MobileNetV2 feature extraction
├── trainModel.py                 # Main training script
├── webcam.py                     # Real-time classification application
│
├── features_dataset.pkl          # Cached feature vectors (~500MB)
├── knn_model.pkl                 # Trained K-NN model
├── svm_model.pkl                 # Trained SVM model
├── scaler.pkl                    # Feature scaler (StandardScaler)
│
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🎮 Usage

### Step 1: Generate Augmented Dataset
Creates balanced dataset with 10× augmentation per image.

```bash
python Augmentation.py
```

**Expected time**: 5-15 minutes  
**Output**: `augmented_dataset/` folder with ~22,716 images

### Step 2: Train Models
Extracts features and trains both K-NN and SVM classifiers.

```bash
python trainModel.py
```

**First run**: 20-40 minutes (feature extraction + training)  
**Subsequent runs**: 5-10 seconds (loads cached features)

**Output**:
```
Total samples: 22716

Class Distribution:
----------------------------------------
Glass        :  3850 images ( 16.9%)
Paper        :  4041 images ( 17.8%)
Cardboard    :  3705 images ( 16.3%)
Plastic      :  3630 images ( 16.0%)
Metal        :  3780 images ( 16.6%)
Trash        :  3710 images ( 16.3%)

Final SVM Accuracy (threshold=0.70): 0.9712 (97.12%)
```

### Step 3: Real-Time Classification
Run webcam application for live predictions.

```bash
python webcam.py
```

**Controls**:
- `q` - Quit application
- `+` - Increase confidence threshold
- `-` - Decrease confidence threshold
- `u` - Toggle debug information

**Display**:
- **Green text**: High confidence prediction (>70%)
- **Orange text**: Trash detection
- **Red text**: Unknown object (<70% confidence)

---

## 📈 Model Performance

### Final Results (SVM with threshold=0.70)

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **97.12%** |
| Test Set Size | 4,544 images |
| Unknown Rejection Rate | 2.0% |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Accuracy |
|-------|-----------|--------|----------|----------|
| Glass | 0.99 | 0.97 | 0.98 | 97.1% |
| Paper | 0.99 | 0.98 | 0.98 | 97.7% |
| Cardboard | 0.99 | 0.97 | 0.98 | 97.3% |
| Plastic | 0.99 | 0.96 | 0.98 | 96.4% |
| Metal | 0.99 | 0.97 | 0.98 | 96.6% |
| Trash | 0.99 | 0.98 | 0.98 | 97.6% |

### Confusion Matrix Analysis

Most common misclassifications:
- **Glass ↔ Metal** (3-4 errors): Both materials are reflective
- **Cardboard ↔ Paper** (4 errors): Both are cellulose-based
- **Plastic ↔ Trash** (4 errors): Many plastic items appear in trash

These are **reasonable errors** that reflect inherent material similarity.

### Classifier Comparison

| Model | Accuracy | Training Time | Prediction Speed | Memory |
|-------|----------|---------------|------------------|---------|
| **SVM** | 97.1% | ~5 min | Fast | 50MB |
| **K-NN** | 96.5% | Instant | Slow | 200MB |

**Recommendation**: SVM with RBF kernel and class weighting for production deployment.

---

## 🔧 Technical Details

### Feature Extraction

**Method**: Transfer Learning with MobileNetV2

```python
Input: Image (224×224×3)
   ↓
MobileNetV2 (pre-trained on ImageNet)
   ↓
Global Average Pooling
   ↓
Output: Feature Vector (1,280 dimensions)
```

**Advantages**:
- Pre-trained on 1.2M images (strong generalization)
- Lightweight architecture (suitable for embedded systems)
- Captures high-level semantic features

### Data Augmentation Techniques

| Technique | Parameters | Purpose |
|-----------|------------|---------|
| Rotation | ±20° | Simulate different orientations |
| Horizontal Flip | 50% probability | Mirror symmetry |
| Zoom | 1.05-1.15× | Scale invariance |
| Perspective Transform | ±10% shift | Viewing angle variations |
| Brightness | ±50 value | Lighting conditions |
| Color Jitter | 0.5-1.5× saturation | Camera sensor variations |
| Gaussian Blur | 3×3, 5×5, 7×7 kernels | Focus variations |
| Random Crop | 80-100% | Position invariance |
| Sharpening | Kernel filter | Edge enhancement |
| Gaussian Noise | 0-25 intensity | Sensor noise simulation |

Each augmented image receives 1-4 randomly combined transformations.

### Class Imbalance Handling

**Problem**: Original dataset had 4.3:1 ratio (Paper: 476, Trash: 110)

**Solution 1 - Balanced Augmentation**:
```
Minority classes → More augmentations
Trash: 110 images → 3,710 augmented (33.7× increase)
Paper: 476 images → 4,041 augmented (8.5× increase)
```

**Solution 2 - Class Weights**:
```python
weight = total_samples / (n_classes × class_samples)

Paper weight: 0.937 (penalized - majority class)
Trash weight: 1.020 (boosted - minority class)
```

**Result**: Balanced performance across all classes (96.4-97.7%)

### Rejection Mechanism

**Confidence-Based Thresholding**:
```python
if max(probabilities) < threshold:
    prediction = "Unknown"
```

**Threshold Selection**:
| Threshold | Accuracy | Rejection Rate | Use Case |
|-----------|----------|----------------|----------|
| 0.50 | 97.9% | 0.7% | High recall (find everything) |
| 0.70 | 97.1% | 2.0% | **Balanced (recommended)** |
| 0.80 | 96.2% | 3.2% | High precision (only confident) |

### Feature Scaling

**StandardScaler**: Normalizes features to zero mean and unit variance

```
Before: [0.001, 150.3, -0.5, 200.8, ...]
After:  [-0.8, 0.1, -0.5, 1.3, ...]
```

**Critical**: Same scaler must be applied during training AND deployment (webcam).

### Model Hyperparameters

**K-Nearest Neighbors**:
- `n_neighbors = 7`: Balance between bias and variance
- `weights = 'distance'`: Closer neighbors have higher influence
- `metric = 'euclidean'`: Standard distance metric

**Support Vector Machine**:
- `kernel = 'rbf'`: Handles non-linear patterns
- `C = 1.0`: Regularization strength
- `gamma = 'scale'`: RBF kernel bandwidth
- `class_weight = 'balanced'`: Handles class imbalance
- `probability = True`: Enables confidence scores

---

## 🎯 Results

### Achievements
✅ **97.1% accuracy** (exceeds 85% requirement)  
✅ **Balanced performance** across all 6 classes (96.4-97.7%)  
✅ **Effective rejection** mechanism (2% unknown rate)  
✅ **Real-time deployment** (15-20 FPS on webcam)  
✅ **Handles class imbalance** (Trash: 97.6% vs original poor performance)

### Sample Predictions

| Input | Predicted Class | Confidence | Actual | Correct? |
|-------|----------------|------------|--------|----------|
| 🥤 Plastic bottle | Plastic | 92% | Plastic | ✅ |
| 📄 White paper | Paper | 88% | Paper | ✅ |
| 🗑️ Chip bag | Trash | 76% | Trash | ✅ |
| 🖐️ Hand | Unknown | 35% | N/A | ✅ |
| 🍺 Glass bottle | Glass | 91% | Glass | ✅ |
| 📦 Cardboard box | Cardboard | 85% | Cardboard | ✅ |

### Limitations

❌ **Struggle with**:
- Heavily damaged/torn materials
- Transparent objects (hard to distinguish from background)
- Items with mixed materials (e.g., juice boxes)
- Very small objects (<5% of frame)
- Extreme lighting conditions

⚠️ **Recommendations**:
- Ensure good lighting when using webcam
- Hold objects at reasonable distance (fill 30-60% of frame)
- Avoid cluttered backgrounds
- Clean/dry items perform better than dirty/wet ones
