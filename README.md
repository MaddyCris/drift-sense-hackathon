# Drift-Sense — Team Master Plan

**Applied Materials Problem Statement (PS2) | Semicon India AI Hackathon**

---

## 📌 Project Overview
During semiconductor manufacturing, inspection and metrology tools zoom in on a specific spot on a wafer die (Reference Image) and later must return to the exact same spot to take measurements. However, mechanical motion stages have precision errors due to:
* **Mechanical drift** over time
* **Vibrations**
* **Thermal expansion/contraction**

Because wafer dies contain highly periodic patterns (e.g., DRAM memory arrays, FinFET transistor arrays) where patterns repeat every few pixels, standard alignment is extremely challenging as multiple regions look almost identical.

The **Drift-Sense** project aims to solve this alignment problem by finding the correct reference pattern location in a noisy, lower-resolution search image.

---

## 🔍 Problem Definition & Constraints

### 📥 Inputs
1. **Reference Image:**
   * Grayscale, $1000 \times 1000$ pixels.
   * High-resolution ($100\times$ zoom).
   * Pixel size = $1\text{ nm}$ (covers a $1\,\mu\text{m} \times 1\,\mu\text{m}$ physical area).
2. **Wide-Search Image:**
   * Grayscale, $1000 \times 1000$ pixels.
   * Lower-resolution ($10\times$ zoom).
   * Pixel size = $10\text{ nm}$ (covers a $10\,\mu\text{m} \times 10\,\mu\text{m}$ physical area — $10\times$ physical area).
   * The reference pattern exists inside this image, shrunk down by $10\times$, and is typically noisier.

### 📤 Outputs
* **Center Coordinate $(x, y)$** in the wide-search image where the reference pattern is located.
* **Tie-break Rule:** If multiple regions match equally well due to periodicity, the algorithm must report the one **closest to the center** of the search image.

### ⚠️ Constraint
* No real dataset is provided. We must build a realistic **synthetic dataset generator** to train and test our algorithms.

---

## 📐 Evaluation & Success Rubric
| Weight | Criterion | Details |
| :---: | :--- | :--- |
| **50%** | **Localization Accuracy & Speed** | Correct $(x, y)$ coordinate within tolerance + fast computation. |
| **30%** | **Synthetic Dataset Realism** | Quality and realism of the dataset generator, backed by literature. |
| **10%** | **Explainability** | Identifying *why* the algorithm fails in hard/edge cases. |
| **Bonus** | **RGB Microscope Generalization** | Generalizing the solution to RGB optical microscope images. |

---

## 🛠 Repository Structure

The project is structured into the following modules:

```text
Drift-sense-Hackathon/
│
├── dataset_generation/        # Module to generate realistic synthetic SEM wafer images
│   ├── .gitkeep
│   └── generate_dataset.py    # Main script for synthetic data generation
│
├── classical_cv/              # Track A: Classical Computer Vision matching pipeline
│   ├── .gitkeep
│   └── localize_classical.py  # Template matching & SIFT/ORB keypoint matching
│
├── deep_learning/             # Track B: Siamese CNN similarity matching
│   ├── .gitkeep
│   └── localize_dl.py         # Siamese model architecture & inference
│
├── evaluation/                # Evaluation harness & benchmark scripts
│   ├── .gitkeep
│   └── evaluate.py            # Runs 30+ test cases, computes accuracy & runtime
│
├── README.md                  # Team master plan and project documentation
└── requirements.txt           # Python dependency requirements
```

---

## 🚀 Our Strategy: Two-Track Matching

To guarantee a working submission while maximizing performance, we employ a two-track strategy:

### 🔹 Track A: Classical Computer Vision (Primary Track)
* **Objective:** Serve as our safety net. A reliable, explainable, and fast algorithm that does not require GPU training.
* **Algorithm Steps:**
  1. Downsample the reference image by the known $10\times$ scale factor.
  2. Run **Normalized Cross-Correlation (NCC)** via OpenCV's `cv2.matchTemplate(..., cv2.TM_CCOEFF_NORMED)`.
  3. Detect all peaks above a threshold due to periodicity.
  4. Apply a tie-break rule: select the peak closest to the center.
  5. *Optional Backup:* Keypoint-based matching (ORB/SIFT + RANSAC).

### 🔹 Track B: Deep Learning (Stretch Track)
* **Objective:** Learn a similarity function that generalizes better to highly noisy or complex cases.
* **Algorithm Steps:**
  1. Build a lightweight **Siamese CNN** with shared weights.
  2. Train using contrastive/triplet loss on thousands of generated synthetic pairs.
  3. At inference, compute embeddings and find the most similar window, applying the center tie-break rule.

---

## 📅 Roadmap & Milestones (July 31 – August 16)

* **Phase 0: Kickoff & Learning Sprint** (Jul 31 – Aug 3)
  * Set up repo, confirm roles, crash-learn core tools (NumPy, OpenCV, PyTorch).
* **Phase 1: Core Build** (Aug 4 – Aug 10)
  * Complete realistic dataset generator and establish working Classical CV pipeline end-to-end.
* **Phase 2: Stretch & Evaluation** (Aug 11 – Aug 13)
  * Train the Deep Learning model, run comparative benchmarks (Track A vs Track B), attempt RGB generalization.
* **Phase 3: Failure Analysis & Docs** (Aug 14 – Aug 15)
  * Conduct root-cause analysis on failures, visualize edge cases, and compile final report/presentation.
* **Phase 4: Final Submission** (Aug 16)
  * Final sanity checks and submit the package.

---

## 📋 Final Submission Checklist
- [ ] `generate_dataset.py` — Documented, runs standalone.
- [ ] `localize_classical.py` — Takes (reference, search) $\rightarrow (x, y)$.
- [ ] `localize_dl.py` — Deep learning inference + training notebook.
- [ ] `evaluate.py` — Runs 30+ test cases, prints success rate and execution time.
- [ ] Failure-case writeup with visualization.
- [ ] Citation document justifying choices (noise models, pattern structures).
- [ ] `requirements.txt` (pip freeze output).
- [ ] Final report/presentation slide deck.
- [ ] Complete submission zip.
