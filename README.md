# ♻️ EcoVision AI — Waste Image Classification

**EcoVision AI** is a deep learning project that aims to automatically classify waste images into six categories using computer vision and transfer learning.

The project uses **PyTorch** and a pretrained **MobileNetV3-Small** model to recognize different types of waste. It is designed as a portfolio project to explore image classification, model evaluation and the development of AI-powered applications.

## 🎯 Project Objectives

The main goal is to build an image classification model capable of identifying the following waste categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

This project explores the different stages of a deep learning workflow:

- Dataset preparation and cleaning
- Image preprocessing and data augmentation
- Transfer learning with MobileNetV3
- Model training and validation
- Performance evaluation
- Model interpretation and visualization

## 📂 Dataset

The project uses the **[TrashNet dataset](https://github.com/garythung/trashnet)**.

It contains 2,527 images divided into six categories:

| Category | Description |
|---|---|
| Cardboard | Cardboard waste |
| Glass | Glass waste |
| Metal | Metal waste |
| Paper | Paper waste |
| Plastic | Plastic waste |
| Trash | General waste |

The dataset is divided into three subsets:

- Training: 70%
- Validation: 10%
- Testing: 20%

## 🧠 Model Architecture

The classification model is based on **MobileNetV3-Small**, pretrained on ImageNet.

Transfer learning is used to take advantage of previously learned visual features.

The approach consists of:

1. Loading the pretrained MobileNetV3-Small model.
2. Freezing the feature extraction layers.
3. Replacing the final classification layer with a new layer containing six outputs.
4. Training the classifier on the TrashNet dataset.

### Training configuration

| Parameter | Value |
|---|---|
| Architecture | MobileNetV3-Small |
| Pretrained weights | ImageNet |
| Input image size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Number of epochs | 10 |
| Device | NVIDIA GPU (CUDA) |

## 🖼️ Image Preprocessing

Images are resized to 224 × 224 pixels and normalized using ImageNet mean and standard deviation.

Data augmentation is applied to the training set:

- Random horizontal flip
- Random rotation
- Color jitter

Validation and test images use deterministic transformations to ensure consistent evaluation.

## 📊 Results

The model was evaluated on the test set containing 505 images.

<|/WritingBlock|>

