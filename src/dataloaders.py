# 1. Imports
from torch.utils.data import DataLoader

from dataset import WasteDataset, CLASS_TO_IDX
from transform import train_pipeline, valid_pipeline, test_pipeline

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data/processed"))


# 2. Définir les paramètres
BATCH_SIZE = 32
NUM_WORKERS = 0


# 3. Récupérer les chemins et labels
train_dir, valid_dir, test_dir = DATA_DIR / 'train', DATA_DIR / 'valid', DATA_DIR / 'test'
train_paths, valid_paths, test_paths = [], [], []
train_labels, valid_labels, test_labels = [], [], []

for category in CLASS_TO_IDX.keys():

    folder_train  = train_dir / category
    image_label = CLASS_TO_IDX[category]

    if folder_train.exists():
        for image_path in folder_train.iterdir() :
            train_paths.append(image_path)
            train_labels.append(image_label)

    folder_valid = valid_dir / category

    if folder_valid.exists():
        for image_path in folder_valid.iterdir():
            valid_paths.append(image_path)
            valid_labels.append(image_label)

    folder_test = test_dir / category

    if folder_test.exists():
        for image_path in folder_test.iterdir():
            test_paths.append(image_path)
            test_labels.append(image_label)

    
# 4. Créer les instances WasteDataset
train_dataset = WasteDataset(train_paths, train_labels, train_pipeline)
valid_dataset = WasteDataset(valid_paths, valid_labels, valid_pipeline)
test_dataset = WasteDataset(test_paths, test_labels, test_pipeline)


# 5. Créer les DataLoaders

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

from collections import Counter

print("Train :", Counter(train_dataset.labels))
print("Validation :", Counter(valid_dataset.labels))
print("Test :", Counter(test_dataset.labels))
