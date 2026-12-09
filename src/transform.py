"""
Pipelines de transformations (torchvision) pour le dataset d'images de déchets.

Trois pipelines sont définis :
    - train_pipeline : redimensionnement + data augmentation + normalisation
    - valid_pipeline : redimensionnement + normalisation (pas d'augmentation)
    - test_pipeline  : identique à valid_pipeline

L'augmentation n'est appliquée qu'à l'entraînement : la validation et le test
doivent rester déterministes pour que les métriques soient comparables d'une
époque / d'un modèle à l'autre.
"""

from torchvision import transforms

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #
# Taille d'entrée attendue par les modèles pré-entraînés sur ImageNet
# (ResNet, EfficientNet, etc.). Les images du dataset font 512x384 : elles sont
# donc redimensionnées en 224x224 (le ratio d'aspect n'est pas conservé).
IMAGE_SIZE = (224, 224)

# Moyenne et écart-type par canal (R, G, B) calculés sur ImageNet.
# À utiliser tels quels avec un modèle pré-entraîné sur ImageNet.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------------------------------- #
# Transformations pour les images d'entraînement
# --------------------------------------------------------------------------- #
train_pipeline = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        # --- Data augmentation (aléatoire, différente à chaque époque) ---
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


# --------------------------------------------------------------------------- #
# Transformations pour la validation
# --------------------------------------------------------------------------- #
valid_pipeline = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


# --------------------------------------------------------------------------- #
# Transformations pour le test
# --------------------------------------------------------------------------- #
test_pipeline = transforms.Compose(
    [
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)
