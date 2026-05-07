


# 🎨 Art Forgery Detection — ResNet-50 + Gaussian Mixture Models

**A complete two-stage Machine Learning pipeline for painting authenticity verification** using deep feature extraction and probabilistic anomaly detection. Built on a curated WikiArt dataset.

---

## 🧠 What This Does

Given a painting, the system answers two important questions:

1. **Who painted this?** — A fine-tuned **ResNet-50** classifies the painting among **22 known artists** (~84% accuracy).
2. **Is it authentic?** — Per-artist **Gaussian Mixture Models (GMMs)** evaluate how well the painting fits the stylistic distribution of the most likely artist. If the log-likelihood falls below a statistical threshold → flagged as **UNKNOWN / Likely Forged**.

> **Key Insight**: You don’t need real forgeries in training. The model learns the density of *genuine* art. Anything outside this distribution is rejected as anomalous.

---

## 🏗️ Pipeline Overview

flowchart TD
    A["Raw Painting Image"] 
    --> B["ResNet-50 Fine-tuning<br/>(22-class Style Classification)"]
    --> C["Deep Feature Extraction<br/>(4096-dim via Patch + Dual Pooling)"]
    --> D["Per-Artist GMM Training<br/>(Density Estimation)"]
    --> E["Log-Likelihood Scoring<br/>+ Statistical Threshold"]
    --> F["Authentic / UNKNOWN-Forged"]


## 📊 Results

| Component                        | Metric                          | Score      |
|----------------------------------|---------------------------------|------------|
| ResNet-50 Classification         | Top-1 Accuracy (22 artists)     | **84.02%** |
| GMM Forgery Detection            | Specificity                     | **97.7%**  |
| GMM Forgery Detection            | False Alarm Rate                | **2.3%**   |
| GMM Attribution                  | Accuracy (when above threshold) | ~60%*      |

> *Note: GMM’s primary role is **authenticity verification**, not artist classification. ResNet-50 handles attribution. The 60% reflects conservative rejection of uncertain cases.

- Best validation accuracy achieved at epoch 18.
- Healthy learning curve with no significant overfitting.
- Stratified 5-Fold Cross Validation performed for robustness.

---

## 🗂️ Dataset

- **Source**: Curated subset of **WikiArt**
- **Artists**: **22** diverse artists spanning Impressionism, Realism, Mannerism, Expressionism, etc.
- **Artists Included**: El Greco, Claude Monet, Camille Pissarro, Vincent van Gogh, Pierre-Auguste Renoir, Pablo Picasso, Rembrandt, Albrecht Dürer, Edgar Degas, Ivan Shishkin, Ivan Aivazovsky, and others.
- **Images per Artist**: Exactly **400** (balanced)
- **Total Images**: **8,800**
- **Split**: 70% Train (6,160) / 15% Val (1,320) / 15% Test (1,320) — **stratified**

**Dataset Link**: https://www.kaggle.com/code/tiwarironak/mlpr2-0

---

## ⚙️ Model Details

### 1. ResNet-50 (Stage 1 — Classification)
- ImageNet pretrained weights (`ResNet50_Weights.IMAGENET1K_V2`)
- Fully fine-tuned **end-to-end** (all layers)
- Final FC layer replaced: `2048 → 22`
- Optimizer: **SGD** (lr=0.001, momentum=0.9)
- Loss: CrossEntropy
- Epochs: 20 (best model saved by validation accuracy)

### 2. Patch-Based Embedding (Stage 2 — Feature Extraction)
- Images divided into overlapping **224×224 patches** (stride=112, max 48 patches)
- Each patch → ResNet-50 backbone (Global Average Pooling) → **2048-d** vector
- **Dual Pooling**:
  - Mean pooling (average style)
  - Max pooling (stylistic extremes)
- Concatenated → **4096-dimensional** embedding
- Final L2 normalization

### 3. GMM (Stage 3 — Authenticity Scoring)
- One GMM per artist
- **n_components=4**, `covariance_type='diag'`
- Trained on 4096-d embeddings of training images
- Stores mean & std of log-likelihoods per artist
- **Rejection Threshold**: `mean - 2.5 × std` (~99th percentile)

---

## 📁 Repository Structure

```bash
art-forgery-detection/
├── resnet_training.ipynb            # Stage 1: Fine-tune ResNet-50
├── embedding_extraction.ipynb       # Stage 2: Extract 4096-d embeddings
├── gmm_training.ipynb               # Stage 3: Fit GMMs + score statistics
├── authenticity_scoring.ipynb       # Inference on new paintings
├── evaluation.ipynb                 # Full evaluation & analysis
├── models/                          # Saved ResNet + GMMs
├── embeddings/                      # .npy files
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

All notebooks are optimized for **Kaggle** (Tesla T4 GPU).

1. Add the WikiArt dataset to your Kaggle session
2. Run `resnet_training.ipynb` → saves `best_resnet50_balanced.pth`
3. Run `embedding_extraction.ipynb` → generates embeddings
4. Run `gmm_training.ipynb` → trains GMMs and saves `score_stats`
5. Use `authenticity_scoring.ipynb` to test any new painting

---

## 📦 Requirements

```txt
torch
torchvision
torchaudio
scikit-learn
numpy
joblib
matplotlib
seaborn
Pillow
tqdm
pandas
```

---

## 🔍 Key Design Decisions

| Decision                        | Rationale |
|-------------------------------|---------|
| `covariance_type='diag'`      | Full covariance (~16M params) infeasible with only 280 samples per artist |
| `n_components=4`              | Captures intra-artist variation (different periods/styles) |
| Patch-based + Dual Pooling    | Combines local texture and global composition; harder for forgers to replicate |
| `k=2.5` threshold             | Conservative ~99th percentile rejection boundary |
| Full fine-tuning              | Painting style differs significantly from ImageNet |

---

## ⚠️ Limitations

- **Closed-world assumption**: Can only attribute to the 22 trained artists
- Threshold is hand-tuned (can be overly conservative)
- Diagonal covariance ignores feature correlations
- Trained on digital reproductions (photographic bias)
- Resolution limited to 224×224 patches

---

## 🔭 Future Work

- Upgrade backbone to **DINOv2**, **CLIP**, or modern vision transformers
- Dimensionality reduction (PCA/UMAP) before GMM
- Simulate forgeries using Neural Style Transfer for better evaluation
- Per-artist adaptive thresholds via cross-validation
- Experiment with **Normalizing Flows** or **Gaussian Processes** for better density estimation


---

## 📄 License

**MIT License** — Free to use with proper attribution.

---

**⭐ If you find this project useful, please star the repository!**

