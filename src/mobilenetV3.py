from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

NUM_CLASSES = 6


def create_model():

    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)

    # Geler les couches de caractéristiques
    for param in model.features.parameters():
        param.requires_grad = False

    return model
