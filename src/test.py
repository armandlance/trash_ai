
# 1. Imports
from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from dataloaders import test_loader
from mobilenetV3 import create_model
from dataset import CLASSES

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modele = create_model()
modele.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)
modele = modele.to(device)
modele.eval()

test_loss = 0
nb_correct_prediction = 0
y_true = []
y_pred = []

for images, labels in test_loader:
    images = images.to(device)
    labels = labels.to(device)

    prediction = modele(images)
    predict_category = torch.argmax(prediction, dim=1)

    correct = (predict_category == labels)
    nb_correct_prediction += correct.sum().item()

    y_true.extend(labels.cpu().numpy())
    y_pred.extend(predict_category.cpu().numpy())

accuracy = accuracy_score(y_true, y_pred)
print(f"Accuracy : {accuracy * 100:.2f}%")

print("\nClassification Report :")
print(classification_report(
    y_true,
    y_pred,
    target_names=CLASSES
))

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix :")
print(cm)

f1 = f1_score(y_true, y_pred, average="macro")
print(f"F1-score macro : {f1:.4f}")



