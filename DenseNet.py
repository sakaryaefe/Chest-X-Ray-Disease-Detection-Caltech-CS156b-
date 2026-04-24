import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import DenseNet121_Weights
from sklearn.metrics import roc_auc_score
from PIL import Image

# Paths 
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
IMG_ROOT    = "/resnick/groups/CS156b/from_central/data"
CKPT_DIR    = "/resnick/groups/CS156b/from_central/2026/peakyblinders/checkpoints"
TEST_DIR    = "/resnick/groups/CS156b/from_central/data/test"
OUT_PATH    = "/resnick/groups/CS156b/from_central/2026/peakyblinders/submission.csv"

os.makedirs(CKPT_DIR, exist_ok=True)

pathology_cols = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices'
]

#augmentation for densenet
mean_fig = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean_fig, std=imagenet_std),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean_fig, std=imagenet_std),
])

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

# model
class DenseNet121(nn.Module):
    def __init__(self, num_classes=9, pretrained=True):
        super(DenseNet121, self).__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
             nn.Linear(in_features, 512),
             nn.BatchNorm1d(512),
             nn.ReLU(),
             nn.Dropout(0.3),
             nn.Linear(512, num_classes),
        )
    def forward(self, x):
        return self.backbone(x)
    
    def freeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:
                 param.requires_grad = (False)
            print("Backbone unfrozen!")

    
class MaskedBCELoss(nn.Module):
    def __init__(self, pos_weight=None):
        super(MaskedBCELoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)
    def forward(self, logits, targets):
        valid_mask  = ~torch.isnan(targets)
        binary_tgts = targets.clone()
        binary_tgts[targets == -1] = 0.0
        binary_tgts = binary_tgts.clamp(0, 1)
        loss = self.bce(logits, binary_tgts) * valid_mask.float()
        return loss.sum() / valid_mask.float().sum().clamp(min=1)

    def forward(self, inputs, targets):
        mask = ~torch.isnan(targets)
        loss = self.bce(inputs, targets)
        masked_loss = loss[mask]
        return masked_loss.mean() if masked_loss.numel() > 0 else torch.tensor(0.0, device=inputs.device)
    
# Pos weights
"""
This is for calculating the pos_weight for each pathology based on the training data distribution.
It is crucial as the model is going to make some predictions on some missing data by utilizing the 
probability calculated by pos_weight and the loss function will be weighted by pos_weight to give 
more importance to the positive samples.
"""

def compute_pos_weights(df, pathology_cols, device):
    weights = []
    for col in pathology_cols:
        n_pos = (df[col] == 1).sum()
        n_neg = (df[col] != 1).sum()
        weights.append(n_neg / max(n_pos, 1))
    pos_weights = torch.tensor(weights, dtype=torch.float32).to(device)
    for col, w in zip(pathology_cols, weights):
        print(f"  {col:<30}  pos_weight: {w:.2f}")
    return pos_weights

# Validation 
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss  = 0.0
    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss   = criterion(logits, labels)
            total_loss += loss.item()
            all_preds.append(torch.sigmoid(logits).cpu().numpy())
            all_targets.append(labels.cpu().numpy())

    all_preds   = np.concatenate(all_preds,   axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    aucs = []
    for i, col in enumerate(pathology_cols):
        t     = all_targets[:, i]
        valid = ~np.isnan(t)
        t_bin = (t[valid] >= 0.5).astype(int)
        p     = all_preds[valid, i]
        if len(np.unique(t_bin)) > 1:
            aucs.append(roc_auc_score(t_bin, p))
        else:
            aucs.append(float('nan'))

    return total_loss / len(loader), np.nanmean(aucs), aucs

# Data loading
df          = pd.read_csv(FILLED_PATH)
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
n_val       = int(len(df_shuffled) * 0.1)
df_train    = df_shuffled.iloc[n_val:]
df_val      = df_shuffled.iloc[:n_val]

train_loader = DataLoader(
    CheXpertDataset(df_train, IMG_ROOT, transform=train_transform),
    batch_size=4, shuffle=True,  num_workers=4, pin_memory=True,
)
val_loader = DataLoader(
    CheXpertDataset(df_val, IMG_ROOT, transform=val_transform),
    batch_size=4, shuffle=False, num_workers=4, pin_memory=True,
)

print(f"Train: {len(df_train)} | Val: {len(df_val)}")


# Training 
EPOCHS        = 30
FREEZE_EPOCHS = 3
LR_HEAD       = 1e-3
LR_BACKBONE   = 1e-4
WEIGHT_DECAY  = 1e-4

device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

pos_weights = compute_pos_weights(df_train, pathology_cols, device)
model       = DenseNet121(num_classes=9, pretrained=True).to(device)
criterion   = MaskedBCELoss(pos_weight=pos_weights)

def make_optimizer(model, freeze):
    if freeze:
        return torch.optim.Adam(
            model.backbone.classifier.parameters(),
            lr=LR_HEAD, weight_decay=WEIGHT_DECAY
        )
    return torch.optim.Adam([
        {'params': [p for n, p in model.backbone.named_parameters()
                    if 'classifier' not in n], 'lr': LR_BACKBONE},
        {'params': model.backbone.classifier.parameters(), 'lr': LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)

model.freeze_backbone()
optimizer = make_optimizer(model, freeze=True)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

best_auc = 0.0

for epoch in range(EPOCHS):
    if epoch == FREEZE_EPOCHS:
        model.unfreeze_backbone()
        optimizer = make_optimizer(model, freeze=False)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS - FREEZE_EPOCHS
        )

    model.train()
    epoch_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        loss = criterion(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        break

    scheduler.step()

    val_loss, mean_auc, aucs = evaluate(model, val_loader, criterion, device)
    print(f"\nEpoch {epoch+1:>3}/{EPOCHS} | "
          f"train loss: {epoch_loss/len(train_loader):.4f} | "
          f"val loss: {val_loss:.4f} | "
          f"mean AUC: {mean_auc:.4f}")
    for col, auc in zip(pathology_cols, aucs):
        print(f"  {col:<30}  AUC: {auc:.4f}" if not np.isnan(auc)
              else f"  {col:<30}  AUC: N/A")

    if mean_auc > best_auc:
        best_auc  = mean_auc
        ckpt_path = os.path.join(CKPT_DIR, "resnet50_best.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"  → Best AUC {best_auc:.4f} saved to {ckpt_path}")
    break 

print(f"\nDone. Best mean AUC: {best_auc:.4f}")

# Inference 
model = DenseNet121(num_classes=9, pretrained=False).to(device)
model.load_state_dict(torch.load(
    os.path.join(CKPT_DIR, "resnet50_best.pt"), map_location=device
))
model.eval()
print("Checkpoint loaded for inference.")

test_dataset = TestDataset(TEST_DIR, transform=val_transform)
test_loader  = DataLoader(
    test_dataset,
    batch_size=4, shuffle=False, num_workers=4, pin_memory=True,
)
print(f"Test images found: {len(test_dataset)}")

all_ids   = []
all_preds = []

with torch.no_grad():
    for images, ids in test_loader:
        images = images.to(device)
        logits = model(images)
        probs  = torch.sigmoid(logits).cpu().numpy()
        preds  = (probs >= 0.5).astype(int)
        all_ids.extend(ids.numpy().tolist())
        all_preds.append(preds)
        break

all_preds  = np.concatenate(all_preds, axis=0)
submission = pd.DataFrame(all_preds, columns=pathology_cols)
submission.insert(0, 'Id', all_ids)
submission = submission.sort_values('Id').reset_index(drop=True)

print(submission.head(10))
print(f"\nSubmission shape: {submission.shape}")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
submission.to_csv(OUT_PATH, index=False)
print(f"\nSubmission saved to: {OUT_PATH}")
