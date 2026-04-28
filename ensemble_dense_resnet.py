"""
Ensemble of Resnet50 and Densenet121 Models for Image Classification: 

This ensemble model is expected to perform better than the individual models, 
as it combines the strengths of both DenseNet and ResNet architectures. 
The ensemble approach can help to reduce overfitting and improve generalization 
by leveraging the diversity of the two models. From the initial tests done using
these two models, we get remarkably good results, and we expect the ensemble to
perform even better. To train the model effectively, we are planning to train 
the individual pathologies separately, as this allows us to focus on the specific 
features relevant to each pathology. We are going to proceed by individually taking 
each pathology, training the model on it, and then combining the predictions from 
both models to get the final output. This approach should help us to achieve better
performance on each pathology, as we can tailor the training process to the specific 
characteristics of each condition. Overall, we are optimistic that this ensemble model 
will yield improved results compared to using either DenseNet or ResNet alone.
"""

import os
from datetime import datetime
import pandas as pd
import numpy as np
from DenseNet import DenseNet121
from ResNet import ResNet50
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_NAME = f"densenet121_best_{RUN_TAG}.pt"
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
IMG_ROOT = "/resnick/groups/CS156b/from_central/data/"
CKPT_DIR = "/resnick/groups/CS156b/from_central/2026/peakyblinders/checkpoints"
TEST_DIR = "/resnick/groups/CS156b/from_central/data/student_labels/test_ids.csv"
OUT_PATH = f"/resnick/groups/CS156b/from_central/2026/peakyblinders/submission_ensemble_dense_resnet_{RUN_TAG}.csv"

os.makedirs(CKPT_DIR, exist_ok=True)

PATHOLOGIES = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices',
]
NUM_CLASSES = len(PATHOLOGIES)

# ── Dataset Class ─────────────────────────────────────────────────────────────
class ChestXRayDataset(Dataset):
    def __init__(self, dataframe, img_root, transform=None):
        self.dataframe = dataframe
        self.img_root = img_root
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.img_root, row['image_id'] + ".jpg")
        image = Image.open(img_path).convert("RGB")
        label = row['label']

        if self.transform:
            image = self.transform(image)

        return image, label


# ── Wrappers for DenseNet and ResNet ──────────────────────────────────────────
class DenseNetWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, num_classes, device='cuda'):
        self.model = DenseNet121(num_classes=num_classes)
        self.device = device
        self.model.to(self.device)

    def fit(self, X, y):
        # Training logic for DenseNet
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()

        dataloader = DataLoader(X, batch_size=32, shuffle=True)
        for epoch in range(5):  # Example: 5 epochs
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

    def predict(self, X):
        # Prediction logic for DenseNet
        self.model.eval()
        dataloader = DataLoader(X, batch_size=32, shuffle=False)
        predictions = []
        with torch.no_grad():
            for images, _ in dataloader:
                images = images.to(self.device)
                outputs = self.model(images)
                preds = torch.argmax(outputs, dim=1)
                predictions.extend(preds.cpu().numpy())
        return np.array(predictions)


class ResNetWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, num_classes, device='cuda'):
        self.model = ResNet50(num_classes=num_classes)
        self.device = device
        self.model.to(self.device)

    def fit(self, X, y):
        # Training logic for ResNet
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = torch.nn.CrossEntropyLoss()

        dataloader = DataLoader(X, batch_size=32, shuffle=True)
        for epoch in range(5):  # Example: 5 epochs
            for images, labels in dataloader:
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

    def predict(self, X):
        # Prediction logic for ResNet
        self.model.eval()
        dataloader = DataLoader(X, batch_size=32, shuffle=False)
        predictions = []
        with torch.no_grad():
            for images, _ in dataloader:
                images = images.to(self.device)
                outputs = self.model(images)
                preds = torch.argmax(outputs, dim=1)
                predictions.extend(preds.cpu().numpy())
        return np.array(predictions)


# ── Ensemble Model ───────────────────────────────────────────────────────────
class EnsembleModel:
    def __init__(self):
        model_densenet = DenseNetWrapper(num_classes=NUM_CLASSES)
        model_resnet = ResNetWrapper(num_classes=NUM_CLASSES)

        self.ensemble = StackingClassifier(
            estimators=[('densenet', model_densenet), ('resnet', model_resnet)],
            final_estimator=LogisticRegression()
        )

    def train(self, X, y):
        self.ensemble.fit(X, y)

    def evaluate(self, X, y):
        predictions = self.ensemble.predict(X)
        return accuracy_score(y, predictions)

    def predict(self, X):
        return self.ensemble.predict(X)


# ── Data Loading and Training ────────────────────────────────────────────────
if __name__ == "__main__":
    # Load data
    data = pd.read_csv(FILLED_PATH)

    # Preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = ChestXRayDataset(data, IMG_ROOT, transform=transform)

    # Split data
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    # Train and evaluate the ensemble model
    ensemble_model = EnsembleModel()
    ensemble_model.train(train_dataset, None)  # Labels are part of the dataset
    accuracy = ensemble_model.evaluate(test_dataset, None)
    print(f"Test Accuracy: {accuracy}")