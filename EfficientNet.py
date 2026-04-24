import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, EfficientNet_B1_Weights, EfficientNet_B2_Weights, EfficientNet_B3_Weights, EfficientNet_B4_Weights, EfficientNet_B5_Weights, EfficientNet_B6_Weights, EfficientNet_B7_Weights
from sklearn.metrics import roc_auc_score
from PIL import Image

# Paths 
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
IMG_ROOT    = "/resnick/groups/CS156b/from_central/data"
CKPT_DIR    = "/resnick/groups/CS156b/from_central/2026/peakyblinders/checkpoints"
TEST_DIR    = "/resnick/groups/CS156b/from_central/data/test"
OUT_PATH    = "/resnick/groups/CS156b/from_central/2026/peakyblinders/submission.csv"

os.makedirs(CKPT_DIR, exist_ok=True)

# all pathologies labels 
pathology_cols = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices'
]

# Augmentation
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

val_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])

# Dataset
class CheXpertDataset(Dataset):
    def __init__(self, df, img_root, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_root  = img_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row      = self.df.iloc[idx]
        img_path = os.path.join(self.img_root, row['Path'])
        image    = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor(
            row[pathology_cols].values.astype(np.float32),
            dtype=torch.float32
        )
        return image, labels

class TestDataset(Dataset):
    def __init__(self, test_dir, transform=None):
        self.paths = sorted([
            os.path.join(test_dir, f)
            for f in os.listdir(test_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path   = self.paths[idx]
        image  = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        fname  = os.path.splitext(os.path.basename(path))[0]
        img_id = int(re.sub(r'\D', '', fname))
        return image, img_id


class EfficientNet(nn.Module):
    def __init__(self, num_classes = 9, pretrained=True, *args, **kwargs):
        super().__init__(*args, **kwargs)