Drift-Sense Hackathon Repository
This repository contains a Deep Learning (Siamese Correlation Network) solution for localizing semiconductor patterns in SEM images. It uses a Two-Stage Coarse-to-Fine Digital Zoom pipeline with CLAHE/Sobel preprocessing to achieve high-accuracy sub-pixel localization.

Setup Instructions
To set up the environment on a fresh machine, ensure you have Python 3.8+ installed.

1.Clone this repository:
   git clone https://github.com/MaddyCris/drift-sense-hackathon.gitcd drift-sense-hackathon
   
2.Install the required dependencies:
bash
pip install -r requirements.txt

Generate a Sample Image Pair

We have provided a standalone script (dataset_generator.py) that generates synthetic SEM-like image pairs (Reference + Search) for testing. It applies realistic noise, astigmatism, and charging effects.

To generate 5 synthetic DRAM image pairs, run:

bash
python dataset_generator.py --samples 5 --output_dir ./test_dataset

This will create a test_dataset/ folder containing:

test_dataset/search/: The 1000x1000 noisy search images.
test_dataset/reference/: The 1000x1000 clean reference images.
test_dataset/labels/labels.csv: The ground truth (x, y) coordinates for each pair.

Run the Localization Inference
The inference.py script is the main entry point for the algorithm. It automatically loads the pre-trained Deep Learning model weights, accepts a reference image path and a search image path, and outputs the predicted center (x, y) coordinate.

To run the inference on the generated sample data, execute:

bash
python inference.py --reference ./test_dataset/reference/sample_00000.png --search ./test_dataset/search/sample_00000.png --weights ./weights/best_model_ml.pth

Expected Output:
The script will process the images through the Two-Stage pipeline and print the predicted coordinates to the terminal:
```text
Predicted Center (x, y): (512.34, 498.75)
text


## 4. Repository Structure
- `inference.py`: The standalone inference script run by judges. Loads the model and outputs `(x, y)`.
- `dataset_generator.py`: Script to generate synthetic image pairs and ground truth labels.
- `weights/best_model_ml.pth`: The pre-trained PyTorch model weights (loaded automatically by `inference.py`).
- `requirements.txt`: Complete list of Python dependencies.
- `presentations/`: Contains the presentation slides and supporting materials.

## 5. Algorithm Methodology & References
1. **SiamFC Architecture**: Bertinetto, L., et al. "Fully-convolutional siamese networks for object tracking." ECCV 2016.
2. **Two-Stage Pipeline**: Inspired by SiamRPN++, utilizing a global Stage 1 prediction to crop a region, followed by a Stage 2 digital zoom refinement for sub-pixel accuracy.
3. **Preprocessing**: CLAHE (Contrast Limited Adaptive Histogram Equalization) and Sobel Edge Detection applied to mimic SEM physics and enhance pattern boundaries.
4. **Data Augmentation**: Restricted rotation (-3 to 3 degrees) and scale (95-105%) applied based on SEM stage drift specifications.





