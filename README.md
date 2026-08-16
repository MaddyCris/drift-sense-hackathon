# Drift-Sense Hackathon Repository

A Deep Learning (Siamese Correlation Network) solution for localizing semiconductor patterns in SEM images. The project uses a Two-Stage Coarse-to-Fine Digital Zoom pipeline with CLAHE preprocessing to achieve sub-pixel localization accuracy.

---

## Key highlights

- Two-stage coarse-to-fine digital-zoom pipeline for robust localization.
- Siamese-based correlation network (inspired by SiamFC / SiamRPN++) for matching reference and search images.
- Preprocessing with CLAHE and Sobel edge detection to mimic SEM imaging physics.
- Data augmentation tuned to SEM drift: small rotations (-3° to 3°) and slight scale changes (95–105%).
- Includes a script to generate synthetic SEM-like test pairs (reference + search) and ground-truth labels.

---

## Requirements

- Python 3.8+
- See `requirements.txt` for full dependency list

---

## Quick start

1. Clone the repository:

```bash
git clone https://github.com/MaddyCris/drift-sense-hackathon.git
cd drift-sense-hackathon
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Generate a sample dataset

A stand-alone script (`dataset_generator.py`) creates synthetic SEM-like image pairs (reference + search) with realistic noise, astigmatism, and charging effects.

To generate 5 synthetic DRAM image pairs:

```bash
python dataset_generator.py --samples 5 --output_dir ./test_dataset
```

This creates the following structure:

- `test_dataset/search/` : 1000×1000 noisy search images
- `test_dataset/reference/` : 1000×1000 clean reference images
- `test_dataset/labels/labels.csv` : ground-truth (x, y) coordinates for each pair

---

## Run the localization inference

The entry point for evaluation is `inference.py`. It loads pre-trained model weights, accepts a reference image and a search image, and outputs predicted (x, y) coordinates.

Example (use the generated sample data):

```bash
python inference.py \
  --reference ./test_dataset/reference/sample_00000.png \
  --search    ./test_dataset/search/sample_00000.png \
  --weights   ./weights/best_model_ml.pth
```

Expected terminal output (example):

```text
Predicted Center (x, y): (512.34, 498.75)
```

Notes:
- Ensure `--weights` points to the correct pre-trained weights file. If weights are not present, the script should either download them (if implemented) or raise a clear error.

---

## Repository structure

- `inference.py` : Standalone inference script (loads model and outputs `(x, y)`).
- `dataset_generator.py` : Generates synthetic image pairs and labels.
- `weights/best_model_ml.pth` : Pre-trained PyTorch model weights (loaded by `inference.py`).
- `requirements.txt` : Python dependencies.
- `presentations/` : Presentation slides and supporting materials.

---

## Algorithm methodology & references

1. SiamFC: Bertinetto, L., et al. "Fully-convolutional siamese networks for object tracking." ECCV 2016.
2. Two-Stage Pipeline: Inspired by SiamRPN++, using a global Stage-1 prediction to crop a region followed by a Stage-2 digital-zoom refinement for sub-pixel accuracy.
3. Preprocessing: CLAHE (Contrast Limited Adaptive Histogram Equalization) and Sobel edge detection to enhance pattern boundaries and mimic SEM contrast.
4. Data augmentation: Restricted rotation (-3° to 3°) and scale (95–105%) based on SEM stage drift.

---

## Tips for judges / evaluators

- Use `dataset_generator.py` to reproduce deterministic test pairs (check for any `--seed` option if available).
- For reproducibility, run experiments inside a virtual environment (venv or conda) and note the exact `requirements.txt` versions.
- If inference runs slowly, try reducing image resolution or profiling the model to identify bottlenecks.

---

## Contact

For questions or issues, open a GitHub Issue or contact the maintainer.
