# ♻️ EcoVision AI — Waste Image Classification

**EcoVision AI** is a deep learning project designed to automatically classify waste images into six categories using computer vision and transfer learning.

The project uses **PyTorch** and a pretrained **MobileNetV3-Small** model to recognize different types of waste. It explores the complete image classification workflow, from dataset preparation to model evaluation.

## 🎯 Project Objectives

The main goal is to build an image classification model capable of identifying six types of waste:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

This project explores several stages of a deep learning workflow:

- Dataset preparation and cleaning
- Image preprocessing and data augmentation
- Transfer learning with MobileNetV3
- Model training and validation
- Performance evaluation
- Model interpretation and visualization

## 📂 Dataset

The project uses the **[TrashNet dataset](https://github.com/garythung/TrashNet)**.

It contains 2,527 images divided into six categories.

| Category | Description |
|---|---|
| Cardboard | Cardboard waste |
| Glass | Glass waste |
| Metal | Metal waste |
| Paper | Paper waste |
| Plastic | Plastic waste |
| Trash | General waste |

### Dataset split

The dataset is divided into three subsets:

| Subset | Percentage | Number of images |
|---|---:|---:|
| Training | 70% | 1,767 |
| Validation | 10% | 252 |
| Testing | 20% | 505 |
| **Total** | **100%** | **2,524** |

*Note: The original dataset contains 2,527 images. The difference in the number of images used here may result from the data preparation and cleaning process.*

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
- Random rotation (10 degrees)
- Color jitter (brightness, contrast and saturation)

Validation and test images use deterministic transformations to ensure consistent evaluation.

## 📈 Training Results

The model was trained for 10 epochs.

The best validation performance was obtained at **epoch 7**, with a validation loss of 0.3461 and a validation accuracy of 89.68%.

| Epoch | Training Accuracy | Validation Accuracy | Validation Loss |
|---:|---:|---:|---:|
| 1 | 68.42% | 82.94% | 0.5478 |
| 2 | 82.80% | 84.13% | 0.4619 |
| 3 | 88.29% | 86.51% | 0.4282 |
| 4 | 89.76% | 88.10% | 0.3939 |
| 5 | 92.87% | 89.29% | 0.3604 |
| 6 | 95.47% | 89.29% | 0.3518 |
| **7** | **96.10%** | **89.68%** | **0.3461** |
| 8 | 97.51% | 87.70% | 0.4264 |
| 9 | 97.45% | 88.49% | 0.4035 |
| 10 | 97.28% | 88.89% | 0.3956 |

The validation loss begins to increase after epoch 7, while training accuracy remains high. This suggests that the model starts to overfit the training data.

The best model checkpoint was therefore saved at epoch 7.

## 🧪 Test Set Evaluation

The selected model was evaluated on the independent test set containing **505 images**.

<|/WritingBlock|>

<WritingBlock id="63823" variant="document">### Overall performance

| Metric | Score |
|---|---:|
| Accuracy | **87.13%** |
| Macro Precision | 0.86 |
| Macro Recall | 0.82 |
| Macro F1-score | **0.8310** |
| Weighted F1-score | 0.87 |

The model correctly classified approximately 87% of the test images.

### Classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardboard | 0.95 | 0.94 | 0.94 | 81 |
| Glass | 0.84 | 0.92 | 0.88 | 100 |
| Metal | 0.80 | 0.85 | 0.83 | 82 |
| Paper | 0.93 | 0.92 | 0.93 | 119 |
| Plastic | 0.83 | 0.83 | 0.83 | 96 |
| Trash | 0.80 | 0.44 | 0.57 | 27 |

### Confusion matrix

Rows represent the actual classes, while columns represent the predicted classes.

| Actual / Predicted | Cardboard | Glass | Metal | Paper | Plastic | Trash |
|---|---:|---:|---:|---:|---:|---:|
| Cardboard | 76 | 0 | 1 | 4 | 0 | 0 |
| Glass | 0 | 92 | 4 | 0 | 4 | 0 |
| Metal | 1 | 8 | 70 | 0 | 2 | 1 |
| Paper | 0 | 2 | 3 | 110 | 2 | 2 |
| Plastic | 2 | 4 | 6 | 4 | 80 | 0 |
| Trash | 1 | 3 | 3 | 0 | 8 | 12 |

## 🔎 Results Analysis

The model achieves promising results, with an overall test accuracy of **87.13%**.

Some categories are classified particularly well:

- **Cardboard:** F1-score of 0.94
- **Paper:** F1-score of 0.93
- **Glass:** F1-score of 0.88

However, the `trash` category remains the main weakness of the model.

Its recall is only 0.44, meaning that the model correctly identifies 12 out of 27 actual trash images. Several of these images are incorrectly classified as plastic.

This may partly be explained by the class imbalance in the training dataset: the `trash` category contains only 96 training images, compared with 416 for `paper`.

These results highlight the importance of evaluating a classification model with per-class metrics rather than relying exclusively on overall accuracy.

## 🚀 Future Improvements

Several improvements could help increase the model's performance:

- Address class imbalance using class weights or targeted data augmentation.
- Fine-tune some of the pretrained MobileNetV3 feature extraction layers.
- Experiment with alternative architectures.
- Visualize model predictions using Grad-CAM to better understand its decisions.
- Develop an interactive application using Streamlit.

## 🛠️ Technologies Used

- **Python**
- **PyTorch**
- **Torchvision**
- **Scikit-learn**
- **Pandas**
- **Matplotlib**
- **Pillow**
- **Streamlit** (planned)

## 📁 Project Structure

```text
trash_ai/
│
├── data/
│   ├── raw/
│   ├── deduplicated/
│   └── processed/
│       ├── train/
│       ├── valid/
│       └── test/
│
├── notebooks/
│
├── src/
│   ├── data_cleaning.py
│   ├── data_splitting.py
│   ├── dataset.py
│   ├── transform.py
│   ├── dataloaders.py
│   ├── mobilenetV3.py
│   ├── train.py
│   └── test.py
│
├── models/
│   └── best_model.pth
│
├── reports/
│
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/EcoVision-AI.git
cd EcoVision-AI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install torch torchvision scikit-learn pandas matplotlib pillow python-dotenv
```

Make sure the TrashNet dataset is downloaded and prepared in the expected directory structure.

## ▶️ Training and Evaluation

To train the model:

```bash
python src/train.py
```

To evaluate the saved model on the test set:

```bash
python src/test.py
```

## 👨‍💻 Author

Developed as a personal deep learning portfolio project to explore computer vision, transfer learning and practical AI development.

---

**Project status:** Model training and initial evaluation completed. Further improvements and application development are planned.