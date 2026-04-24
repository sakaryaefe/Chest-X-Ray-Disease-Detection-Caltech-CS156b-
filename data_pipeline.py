import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image 

# Paths 
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
IMG_ROOT    = "/resnick/groups/CS156b/from_central/data/train"

df = pd.read_csv(FILLED_PATH)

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

# Train / val split 
val_frac    = 0.1
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
n_val       = int(len(df_shuffled) * val_frac)

df_train = df_shuffled.iloc[n_val:]
df_val   = df_shuffled.iloc[:n_val]

train_dataset = CheXpertDataset(df_train, IMG_ROOT, transform=train_transform)
val_dataset   = CheXpertDataset(df_val,   IMG_ROOT, transform=val_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)

print(f"Train: {len(train_dataset)} images")
print(f"Val:   {len(val_dataset)} images")
print(f"Train batches: {len(train_loader)}")
print(f"Val batches:   {len(val_loader)}")

# Masked BCE loss 
class MaskedBCELoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = torch.nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, logits, targets):
        valid_mask  = ~torch.isnan(targets)
        binary_tgts = targets.clone()
        binary_tgts[targets == -1] = 0.0
        binary_tgts = binary_tgts.clamp(0, 1)
        loss = self.bce(logits, binary_tgts) * valid_mask.float()
        return loss.sum() / valid_mask.float().sum().clamp(min=1)

criterion = MaskedBCELoss()

print("\nData pipeline ready.")
print(f"  Pathologies : {len(pathology_cols)}")
print(f"  Label dtype : {torch.float32}")
print(f"  Image size  : 512x512")