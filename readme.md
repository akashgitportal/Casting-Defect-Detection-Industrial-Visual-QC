# 🔧 Casting Defect Detection — Industrial Visual QC

Automated visual quality inspection for submersible pump impeller castings, built with **PyTorch**. The system classifies a casting as **OK** or **defective** and returns a **Grad-CAM heatmap** showing *where* the model found defect evidence — so every decision is explainable, not a black box.

Served two ways: a **FastAPI** REST service (`/predict`, `/gradcam`) and a **Streamlit** UI for live inspection.

> **TL;DR** — I solved the same problem three ways (a CNN from scratch, a frozen ResNet50, and a fine-tuned ResNet50), evaluated them on the metric that actually matters for QC (**defect recall**, not raw accuracy), and added Grad-CAM interpretability. The from-scratch CNN reached **100% defect recall** — zero missed defects.

---

## 📋 Table of Contents
- [Problem](#problem)
- [Demo](#demo)
- [Results: Three Approaches Compared](#results-three-approaches-compared)
- [Why Defect Recall, Not Accuracy](#why-defect-recall-not-accuracy)
- [Interpretability with Grad-CAM](#interpretability-with-grad-cam)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Approach in Detail](#approach-in-detail)
- [Limitations & Future Work](#limitations--future-work)
- [Dataset](#dataset)

---

## Problem

On a casting production line, impellers are inspected manually for defects — blowholes, surface irregularities, edge chips. Manual inspection is slow, inconsistent across shifts, and misses subtle flaws as inspectors fatigue. The cost of a **missed defect** (a faulty part shipped to a customer) is far higher than the cost of a **false alarm** (re-inspecting a good part).

This project automates that inspection with a deep learning classifier, and — critically for an industrial setting — makes every decision **auditable** via Grad-CAM, because no one deploys a black-box classifier on a production line without being able to show *why* a part was rejected.

---

## Demo

> _Add screenshots to an `assets/` folder and they'll render here._

**Streamlit UI — upload a casting, get a verdict + heatmap**

![Streamlit demo](assets/streamlit_demo.png)

**Grad-CAM contrast — defect evidence on defective vs. OK parts**

![Grad-CAM contrast](assets/gradcam_contrast.png)

On **defective** parts the heatmap concentrates on the casting's machined surfaces (the rim and hub, where defects occur). On **OK** parts the defect-evidence response is weak and scattered — confirming the model responds to real defect features, not framing or lighting artifacts.

---

## Results: Three Approaches Compared

I built three models to study the trade-off between a custom architecture and transfer learning.

| Metric | From-scratch CNN | Frozen ResNet50 | Fine-tuned ResNet50 |
|---|---|---|---|
| **Approach** | Custom architecture | Feature extraction | Feature extraction + fine-tuning |
| **Test accuracy** | 99.86% | 98.88% | 99.86% |
| **Defect recall** | **100%** (0 missed) | 99.12% (4 missed) | 99.78% (1 missed) |
| **False negatives** | 0 | 4 | 1 |
| **False positives** | 1 | 4 | 0 |
| **Trainable params** | ~16.8M | ~4,098 | ~15.0M |
| **Epochs to converge** | 10 | 5 | 5 (+5 head) |
| **Design effort** | High | Lowest | Medium |

**Key takeaway:** transfer learning is *not* automatically better. With enough data (~6,600 training images) on a visually clean domain, a custom CNN matched a fine-tuned ResNet50 and beat the frozen one on defect recall. Transfer learning's real advantage shows in the **low-data regime** and when the target domain resembles ImageNet — neither was fully the case here. The two top models even fail in *mirror-image* ways: the from-scratch CNN never misses a defect (1 false positive), while the fine-tuned ResNet never over-flags (1 false negative). For QC, the from-scratch model's error direction is the safer one.

---

## Why Defect Recall, Not Accuracy

Accuracy treats both error types as equal. In quality inspection they are not:

- **False negative** (model says OK, part is defective) → defective part ships → expensive, reputational damage.
- **False positive** (model says defective, part is OK) → good part re-inspected → minor wasted labor.

So the headline metric is **defect recall**: of all genuinely defective parts, how many did we catch? The from-scratch CNN caught **all 453** defective parts in the test set — zero false negatives. In production you'd also **tune the decision threshold** to trade a few false positives for catching that last defect, matching the model's error profile to the real business cost.

---

## Interpretability with Grad-CAM

Grad-CAM uses **forward and backward hooks** on the last ResNet block (`layer4`) to capture feature maps and gradients, producing a heatmap of where the evidence for "defective" lives. The map is derived from a 7×7 feature grid (a 224×224 input downsampled 32×), so it localizes to *regions*, not exact pixels — for pixel-level defect boundaries, a segmentation model would be the next step.

This isn't a nice-to-have. In industrial QC, interpretability is a **deployment requirement**: a confidence score people act on has to be a confidence score they can audit.

---

## Tech Stack

- **PyTorch** / **torchvision** — model training, transfer learning, fine-tuning
- **ResNet50** (ImageNet-pretrained) — transfer learning backbone
- **Grad-CAM** (via PyTorch hooks) — interpretability
- **FastAPI** + **Uvicorn** — REST serving (`/predict`, `/gradcam`)
- **Streamlit** — interactive inspection UI
- **scikit-learn** — confusion matrix, precision/recall/F1
- **Pillow**, **NumPy**, **Matplotlib**

---

## Project Structure

```
casting-defect-api/
├── app/
│   ├── __init__.py
│   ├── model.py          # load weights, predict(), Grad-CAM
│   └── main.py           # FastAPI endpoints
├── models/
│   └── casting_resnet_finetuned.pth
├── notebooks/
│   ├── 01_cnn_from_scratch.ipynb
│   ├── 02_transfer_learning.ipynb
│   ├── 03_finetuning.ipynb
│   └── 04_gradcam.ipynb
├── assets/               # screenshots for the README
├── streamlit_app.py      # Streamlit UI
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# clone
git clone https://github.com/akashgitportal/casting-defect-api.git
cd casting-defect-api

# virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# install
pip install -r requirements.txt
```

Place the trained weights at `models/casting_resnet_finetuned.pth`.

---

## Usage

### FastAPI service

```bash
uvicorn app.main:app --reload
```

Open the auto-generated interactive docs at **http://127.0.0.1:8000/docs**.

| Endpoint | Method | Returns |
|---|---|---|
| `/` | GET | Health check |
| `/predict` | POST | JSON: prediction, confidence, defect probability |
| `/gradcam` | POST | PNG: Grad-CAM heatmap overlay |

Example response from `/predict`:

```json
{
  "prediction": "def_front",
  "confidence": 0.9998,
  "defect_probability": 0.9998
}
```

### Streamlit UI

```bash
streamlit run streamlit_app.py
```

Opens at **http://localhost:8501** — upload a casting to get the verdict, defect probability, and Grad-CAM overlay, plus a model-comparison panel.

---

## Approach in Detail

**1. CNN from scratch** — Three convolutional blocks (channels 1→16→32→64), max-pooling halving spatial size 128→64→32→16, two fully-connected layers. Built to *understand* convolutions, pooling, and the training loop from the ground up rather than to maximize score. Result: 99.86% accuracy, 100% defect recall.

**2. Transfer learning (feature extraction)** — Loaded an ImageNet-pretrained ResNet50, froze the entire backbone, replaced the 1000-class head with a 2-class head. Only ~4,000 parameters trained. The frozen ImageNet features (tuned for everyday color photos) couldn't fully adapt to grayscale castings, so it missed 4 defects.

**3. Fine-tuning** — Unfroze the last ResNet block (`layer4`) and trained at a **100× lower learning rate** (1e-5) to adapt the late, task-specific features to the casting domain *without catastrophic forgetting*. This recovered most of the gap — defect recall climbed from 99.12% to 99.78%.

**4. Grad-CAM** — Added interpretability via forward/backward hooks to visualize and validate that the model attends to real defect regions.

---

## Limitations & Future Work

- **Model calibration.** The model outputs very high-confidence probabilities (often near 1.0). Deep networks are typically over-confident and poorly calibrated, so these values are indicative, not true reliability estimates. **Temperature scaling** would make them meaningful before anyone makes accept/reject decisions on them.
- **Clean benchmark vs. real line.** This dataset has controlled lighting and visually distinct defects. A real production line has lighting drift, dirt, and novel defect types. Deployment would require **distribution-drift monitoring** and periodic retraining on real line images, tracking **defect recall continuously** rather than trusting a one-time test score.
- **Coarse localization.** Grad-CAM highlights regions, not exact defect boundaries. A **segmentation model** (e.g. U-Net) would give pixel-level defect maps.
- **Decision threshold tuning.** The accept/reject threshold should be tuned to the real cost asymmetry rather than left at the default 0.5.

---

## Dataset

[Real-life Industrial Dataset of Casting Product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) by Ravirajsinh Dabhi (Kaggle) — ~7,300 grayscale images of submersible pump impeller castings, labeled `ok_front` / `def_front`, pre-split into train/test.

---

_Built as a portfolio project demonstrating the full deep-learning lifecycle: from-scratch modeling, transfer learning, fine-tuning, interpretability, and deployment._