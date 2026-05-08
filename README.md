Salient Object Detection (SOD) using CNN
📌 Overview

This project implements a Salient Object Detection (SOD) system using a custom Convolutional Neural Network (CNN) built from scratch in PyTorch.
The goal is to detect and segment the most visually important object in an image and generate a pixel-wise saliency mask.

The project follows a full end-to-end machine learning pipeline including data preprocessing, model design, training, evaluation, and visualization.

Project Structure
SOD-Project/
│
├── data_loader.py          # Dataset loading and preprocessing
├── sod_model.py            # CNN encoder-decoder model
├── train.py                # Training loop
├── evaluate.py             # Evaluation metrics + visualization
├── SODproject.ipynb        # Demo notebook (inference)
├── sod_model_weights.pth   # Trained model weights
├── SODproject.pdf          # Project report
├── README.md               # Project documentation
Dataset
Dataset used: DUTS (Deep Unified Saliency Dataset)
Training images: 8695
Validation images: 1858
Test images: 5019
Preprocessing:
Resize images to 224 × 224
Normalize pixel values to [0,1]
Convert masks to grayscale
Data augmentation applied (flip, brightness, crop)
Model Architecture

A custom Encoder–Decoder CNN was implemented:

Encoder:
Conv2D (3 → 64) + ReLU + MaxPooling
Conv2D (64 → 128) + ReLU + MaxPooling
Conv2D (128 → 256) + ReLU + MaxPooling
Decoder:
ConvTranspose2D (256 → 128)
ConvTranspose2D (128 → 64)
ConvTranspose2D (64 → 1)
Sigmoid activation
Output:
1-channel saliency mask (224 × 224)
Training Details
Optimizer: Adam
Learning Rate: 0.001
Batch Size: 16
Epochs: 20
Loss Function:
Binary Cross Entropy (BCE)
IoU Loss (weighted 0.5)
Evaluation Results
Metric	Value
IoU	0.2949
Precision	0.4960
Recall	0.5005
F1-Score	0.4262
Demo (Inference)

The model supports real-time inference:

Input:
Any RGB image
Output:
Predicted saliency mask
Overlay visualization (mask + original image)
How to Run
1. Install dependencies
pip install torch opencv-python numpy matplotlib scikit-learn albumentations
2. Train model
python train.py
3. Evaluate model
python evaluate.py
4. Run demo

Open SODproject.ipynb and:

Load model
Upload image
Run prediction cell
Key Features
CNN built from scratch (no pretrained models)
Full ML pipeline implementation
Data augmentation included
Evaluation with multiple metrics
Visualization of results
Limitations
Coarse segmentation boundaries
Moderate IoU score due to simple architecture
No pretrained backbone used
Future Improvements
Add Batch Normalization and Dropout
Use deeper CNN architecture
Experiment with Dice Loss
Use pretrained encoders (e.g., ResNet)
Improve segmentation sharpness
Technologies Used
Python
PyTorch
OpenCV
NumPy
Matplotlib
Scikit-learn
Google Colab
