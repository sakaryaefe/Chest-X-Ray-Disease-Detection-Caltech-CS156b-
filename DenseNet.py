from datetime import datetime
import os
import re
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from torchvision.models import DenseNet121_Weights
from sklearn.metrics import roc_auc_score
from PIL import Image
from tqdm import tqdm


# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

# ── Run identity ──────────────────────────────────────────────────────────────
RUN_TAG    = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_NAME = f"densenet121_best_{RUN_TAG}.pt"

# ── Paths ─────────────────────────────────────────────────────────────────────
FILLED_PATH = "/resnick/groups/CS156b/from_central/2026/peakyblinders/train_avg_filled.csv"
IMG_ROOT    = "/resnick/groups/CS156b/from_central/data/"
CKPT_DIR    = "/resnick/groups/CS156b/from_central/2026/peakyblinders/checkpoints"
TEST_DIR    = "/resnick/groups/CS156b/from_central/data/student_labels/test_ids.csv"
OUT_PATH    = f"/resnick/groups/CS156b/from_central/2026/peakyblinders/submission_densenet_{RUN_TAG}.csv"

os.makedirs(CKPT_DIR, exist_ok=True)

PATHOLOGIES = [
    'No Finding', 'Enlarged Cardiomediastinum', 'Cardiomegaly',
    'Lung Opacity', 'Pneumonia', 'Pleural Effusion',
    'Pleural Other', 'Fracture', 'Support Devices',
]
NUM_CLASSES = len(PATHOLOGIES)

# ── Hyperparameters ───────────────────────────────────────────────────────────
IMG_SIZE       = 224          # DenseNet121 was pretrained at 224; keep native size
BATCH          = 32           # DenseNet is memory-heavier than ResNet50
EPOCHS         = 30
FREEZE_EPOCHS  = 3
WARMUP_EPOCHS  = 1
LR_HEAD        = 1e-3
LR_BACKBONE    = 1e-4
WEIGHT_DECAY   = 1e-4
EMA_DECAY      = 0.999
GRAD_CLIP      = 1.0
NUM_WORKERS    = 8
POS_WEIGHT_CAP = 20.0

# ── Augmentation ──────────────────────────────────────────────────────────────
# Same rationale as ResNet50 script: hflip + small affine are safe for CXR;
# no colour jitter because the images are grayscale.
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
])


# ── Datasets ──────────────────────────────────────────────────────────────────
class XrayDataset(Dataset):
    """Training / validation dataset.  Skips unreadable files gracefully."""

    def __init__(self, df, img_root, transform=None):
        self.df        = df.reset_index(drop=True)
        self.img_root  = img_root
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        n = len(self.df)
        for offset in range(n):
            row      = self.df.iloc[(idx + offset) % n]
            img_path = os.path.join(self.img_root, row['Path'])
            try:
                image = Image.open(img_path).convert('RGB')
                break
            except (FileNotFoundError, OSError):
                continue
        else:
            raise RuntimeError("No readable images in dataset.")
        if self.transform:
            image = self.transform(image)
        labels = torch.tensor(
            row[PATHOLOGIES].values.astype(np.float32),
            dtype=torch.float32,
        )
        return image, labels


class TestDataset(Dataset):
    """Test dataset — reads image IDs from the official CSV."""

    def __init__(self, test_csv, img_root, transform=None):
        test_df        = pd.read_csv(test_csv)
        self.paths     = [os.path.join(img_root, p) for p in test_df['Path']]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path  = self.paths[idx]
        image = Image.open(path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        fname  = os.path.splitext(os.path.basename(path))[0]
        img_id = int(re.sub(r'\D', '', fname))
        return image, img_id


# ── Model ─────────────────────────────────────────────────────────────────────
class DenseNet121(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        in_features   = self.backbone.classifier.in_features

        # Replace classifier with a two-layer head (mirrors the ResNet50 head).
        # LayerNorm instead of BatchNorm1d: more stable at small batch sizes and
        # compatible with AMP without the running-stats caveats of BN.
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze everything except the classifier head."""
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:
                param.requires_grad_(False)
        # Keep BN layers in eval mode so frozen stats don't update.
        for name, module in self.backbone.named_modules():
            if 'classifier' not in name and isinstance(module, nn.BatchNorm2d):
                module.eval()
        print("  Backbone frozen (head only).")

    def unfreeze_backbone(self):
        """Re-enable gradients for all parameters."""
        for param in self.backbone.parameters():
            param.requires_grad_(True)
        print("  Backbone unfrozen — full fine-tune.")

    def train(self, mode=True):
        super().train(mode)
        # While backbone is still frozen, keep its BN layers in eval mode.
        if mode and not next(iter(self.backbone.parameters())).requires_grad:
            for name, module in self.backbone.named_modules():
                if 'classifier' not in name and isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self


# ── Loss ──────────────────────────────────────────────────────────────────────
class MaskedBCELoss(nn.Module):
    """BCE that ignores NaN and uncertain (-1) labels entirely."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)

    def forward(self, logits, targets):
        valid = (~torch.isnan(targets)) & (targets != -1)
        tgt   = torch.where(valid, targets, torch.zeros_like(targets))
        loss  = self.bce(logits, tgt) * valid.float()
        return loss.sum() / valid.float().sum().clamp(min=1)


def compute_pos_weights(df, cols, device, cap=POS_WEIGHT_CAP):
    weights = []
    for col in cols:
        n_pos = (df[col] == 1).sum()
        n_neg = (df[col] == 0).sum()
        w     = n_neg / max(n_pos, 1)
        weights.append(min(float(w), cap))
    pw = torch.tensor(weights, dtype=torch.float32, device=device)
    for col, w in zip(cols, weights):
        print(f"  {col:<30}  pos_weight: {w:.2f}")
    return pw


# ── EMA ───────────────────────────────────────────────────────────────────────
class EMA:
    """Exponential moving average of model weights."""

    def __init__(self, model, decay=EMA_DECAY):
        self.decay  = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v.detach())


# ── LR schedule ───────────────────────────────────────────────────────────────
def cosine_warmup(optimizer, warmup_steps, total_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_dtype):
    model.eval()
    total_loss  = 0.0
    all_preds   = []
    all_targets = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        with autocast(dtype=amp_dtype):
            logits = model(images)
            loss   = criterion(logits, labels)
        total_loss += loss.item()
        all_preds.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    all_preds   = np.concatenate(all_preds,   axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    aucs = []
    for i in range(NUM_CLASSES):
        t     = all_targets[:, i]
        valid = (~np.isnan(t)) & (t != -1)
        if valid.sum() == 0:
            aucs.append(float('nan'))
            continue
        t_bin = (t[valid] >= 0.5).astype(int)
        p     = all_preds[valid, i]
        if len(np.unique(t_bin)) > 1:
            aucs.append(roc_auc_score(t_bin, p))
        else:
            aucs.append(float('nan'))

    return total_loss / len(loader), np.nanmean(aucs), aucs


# ── Data ──────────────────────────────────────────────────────────────────────
df          = pd.read_csv(FILLED_PATH)
df_shuffled = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
n_val       = int(len(df_shuffled) * 0.1)
df_train    = df_shuffled.iloc[n_val:].reset_index(drop=True)
df_val      = df_shuffled.iloc[:n_val].reset_index(drop=True)

train_loader = DataLoader(
    XrayDataset(df_train, IMG_ROOT, transform=train_transform),
    batch_size=BATCH, shuffle=True, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True, drop_last=True,
)
val_loader = DataLoader(
    XrayDataset(df_val, IMG_ROOT, transform=val_transform),
    batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS,
    pin_memory=True, persistent_workers=True,
)
print(f"Train: {len(df_train)} | Val: {len(df_val)}")

# ── Setup ─────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

pos_weights = compute_pos_weights(df_train, PATHOLOGIES, device)
model       = DenseNet121(num_classes=NUM_CLASSES, pretrained=True).to(device)
model       = model.to(memory_format=torch.channels_last)
criterion   = MaskedBCELoss(pos_weight=pos_weights)
amp_dtype   = torch.float16


def make_optimizer(model, freeze):
    if freeze:
        return torch.optim.AdamW(
            model.backbone.classifier.parameters(),
            lr=LR_HEAD, weight_decay=WEIGHT_DECAY,
        )
    return torch.optim.AdamW([
        {'params': [p for n, p in model.backbone.named_parameters()
                    if 'classifier' not in n], 'lr': LR_BACKBONE},
        {'params': model.backbone.classifier.parameters(), 'lr': LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)


model.freeze_backbone()
optimizer       = make_optimizer(model, freeze=True)
steps_per_epoch = len(train_loader)
scheduler       = cosine_warmup(
    optimizer,
    warmup_steps=WARMUP_EPOCHS * steps_per_epoch,
    total_steps=EPOCHS * steps_per_epoch,
)
scaler = GradScaler()
ema    = EMA(model, decay=EMA_DECAY)

best_auc = 0.0

# ── Training loop ─────────────────────────────────────────────────────────────
for epoch in range(EPOCHS):

    # Switch from head-only to full fine-tune after FREEZE_EPOCHS.
    if epoch == FREEZE_EPOCHS:
        model.unfreeze_backbone()
        optimizer = make_optimizer(model, freeze=False)
        scheduler = cosine_warmup(
            optimizer,
            warmup_steps=WARMUP_EPOCHS * steps_per_epoch,
            total_steps=(EPOCHS - FREEZE_EPOCHS) * steps_per_epoch,
        )
        ema = EMA(model, decay=EMA_DECAY)   # restart EMA after regime change

    model.train()
    epoch_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)

    for images, labels in pbar:
        images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(dtype=amp_dtype):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(model)

        epoch_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    # Evaluate using the EMA weights without disturbing the live model.
    saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(ema.shadow)
    val_loss, mean_auc, aucs = evaluate(model, val_loader, criterion, device, amp_dtype)
    model.load_state_dict(saved)
    del saved

    print(f"\nEpoch {epoch+1:>3}/{EPOCHS} | "
          f"train loss: {epoch_loss/len(train_loader):.4f} | "
          f"val loss: {val_loss:.4f} | "
          f"mean AUC (EMA): {mean_auc:.4f}")
    for col, auc in zip(PATHOLOGIES, aucs):
        print(f"  {col:<30}  AUC: {auc:.4f}" if not np.isnan(auc)
              else f"  {col:<30}  AUC: N/A")

    if mean_auc > best_auc:
        best_auc  = mean_auc
        ckpt_path = os.path.join(CKPT_DIR, MODEL_NAME)
        torch.save(ema.shadow, ckpt_path)
        print(f"  → Best AUC {best_auc:.4f} saved to {ckpt_path}")

print(f"\nDone. Best mean AUC (EMA): {best_auc:.4f}")


# ── Inference ─────────────────────────────────────────────────────────────────
model = DenseNet121(num_classes=NUM_CLASSES, pretrained=False).to(device)
model.load_state_dict(torch.load(
    os.path.join(CKPT_DIR, MODEL_NAME), map_location=device
))
model = model.to(memory_format=torch.channels_last).eval()
print("EMA checkpoint loaded for inference.")

test_dataset = TestDataset(TEST_DIR, IMG_ROOT, transform=val_transform)
test_loader  = DataLoader(
    test_dataset, batch_size=BATCH, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True,
)
print(f"Test images found: {len(test_dataset)}")

all_ids   = []
all_probs = []

with torch.no_grad(), autocast(dtype=amp_dtype):
    for images, ids in tqdm(test_loader, desc="Inference"):
        images  = images.to(device, non_blocking=True, memory_format=torch.channels_last)
        # Test-time augmentation: average original + horizontal flip probabilities.
        probs_a = torch.sigmoid(model(images).float())
        probs_b = torch.sigmoid(model(torch.flip(images, dims=[3])).float())
        probs   = (probs_a + probs_b) / 2.0
        all_ids.extend(ids.numpy().tolist())
        all_probs.append(probs.cpu().numpy())

all_probs  = np.concatenate(all_probs, axis=0)
submission = pd.DataFrame(all_probs, columns=PATHOLOGIES)
submission.insert(0, 'Id', all_ids)
submission = submission.sort_values('Id').reset_index(drop=True)

print(submission.head(10))
print(f"\nSubmission shape: {submission.shape}")

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
submission.to_csv(OUT_PATH, index=False, float_format="%.6f")
print(f"\nSubmission saved to: {OUT_PATH}")