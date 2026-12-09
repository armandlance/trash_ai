# 1. Imports
import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path


# 2. Définir les classes
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


CLASS_TO_IDX = {
    "cardboard" : 0,
    "glass" : 1,
    "metal" : 2,
    "paper" : 3,
    "plastic" : 4,
    "trash" : 5
}


# 3. Classe WasteDataset
class WasteDataset(Dataset):

    # 4. Initialisation
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        assert len(self.image_paths) == len(self.labels)

    # 5. Longueur
    def __len__(self):
        return len(self.image_paths)

    # 6. Récupérer une image
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        with Image.open(img_path) as image:
            img = image.convert("RGB")
            label = self.labels[idx]
            
            if self.transform:
                img = self.transform(img)

        return img, label