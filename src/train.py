
# 1. Imports
import torch
import torch.nn as nn

import dataloaders
from dataloaders import train_loader, valid_loader
import mobilenetV3

print("Fichier dataloaders utilisé :", dataloaders.__file__)
print("Batch size réel :", dataloaders.train_loader.batch_size)

EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
best_valid_loss = float("inf")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

modele = mobilenetV3.create_model()
modele = modele.to(device)

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, modele.parameters()),
    lr=LEARNING_RATE
)

print("Device utilisé :", device)
print("Nombre d'images train :", len(train_loader.dataset))
print("Nombre d'images validation :", len(valid_loader.dataset))
print("Nombre de batches train :", len(train_loader))

images, labels = next(iter(train_loader))

print("Shape images :", images.shape)
print("Shape labels :", labels.shape)
print("Labels présents :", torch.unique(labels))

#Apprentissage du modèle
for epoch in range(EPOCHS):

    modele.train()
    modele.features.eval()
    run_loss = 0.0

    nb_correct_prediction = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        prediction = modele(images)
        predict_category = torch.argmax(prediction, dim=1)

        correct = (predict_category == labels)
        nb_correct_prediction += correct.sum().item()

        loss = loss_function(prediction, labels)
        loss.backward()

        optimizer.step()

        run_loss += loss.item()

    print(f"-------------------------ECHOS : {epoch + 1}-------------------------")
    print('-------------------------TRAINING-------------------------')
    print(f"Loss Train: {run_loss / len(train_loader):.4f}")
    print(f"Accuracy : {nb_correct_prediction / len(train_loader.dataset) * 100:.2f}%")





#Validation du modèle
    modele.eval()

    valid_loss = 0.0
    valid_nb_correct_prediction = 0

    with torch.no_grad():

        for images, labels in valid_loader:
            images = images.to(device)
            labels = labels.to(device)

            prediction = modele(images)
            predict_category = torch.argmax(prediction, dim=1)

            correct = (predict_category == labels)
            valid_nb_correct_prediction += correct.sum().item()

            loss = loss_function(prediction, labels)
            valid_loss += loss.item()

        mean_valid_loss = valid_loss / len(valid_loader)
        if mean_valid_loss < best_valid_loss:
            best_valid_loss = mean_valid_loss

            torch.save(
                modele.state_dict(),
                'models/best_model.pth'
            )
            print('Meilleur modèle sauvegardé dans le dossier models')

    print('-------------------------VALIDATION-------------------------')
    print(f"Loss Validation : {mean_valid_loss:.4f}")
    print(f"Accuracy : {valid_nb_correct_prediction / len(valid_loader.dataset) * 100:.2f}%")
