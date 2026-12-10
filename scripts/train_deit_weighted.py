import os
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import timm

from PIL import Image
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/aptos"
RUN_DIR = ROOT / "experiments/deit_small_weighted_run2"

if RUN_DIR.exists():
    raise FileExistsError(
        f"{RUN_DIR} already exists. Existing experiment will not be overwritten."
    )

RUN_DIR.mkdir(parents=True)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 10
IMAGE_SIZE = 224

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Device:", device)
print("PyTorch:", torch.__version__)
print("timm:", timm.__version__)

train_df = pd.read_csv(DATA_DIR / "train_metadata.csv")
val_df = pd.read_csv(DATA_DIR / "validation_metadata.csv")

IMAGE_DIRS = {
    "train": DATA_DIR / "train_images",
    "validation": DATA_DIR / "val_images",
}

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class APTOSDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = self.image_dir / f"{row['id_code']}.png"
        image = Image.open(image_path).convert("RGB")
        label = int(row["dr_grade"])

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)

train_dataset = APTOSDataset(
    train_df, IMAGE_DIRS["train"], train_transform
)
val_dataset = APTOSDataset(
    val_df, IMAGE_DIRS["validation"], eval_transform
)

# Match EfficientNet-B0 Run 2 class weights.
class_counts = (
    train_df["dr_grade"].value_counts().sort_index().values
)

class_weights = len(train_df) / (
    len(class_counts) *
    torch.tensor(class_counts, dtype=torch.float32)
)
class_weights = class_weights.to(device)

# Fresh seeded generator for reproducible shuffle order.
generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Class counts:", class_counts)
print("Class weights:", class_weights)

# Same DeiT-S architecture as the original baseline.
set_seed(SEED)

model = timm.create_model(
    "deit_small_patch16_224",
    pretrained=True,
    num_classes=5
).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-4
)

print("Model parameters:", sum(
    p.numel() for p in model.parameters()
))

def train_one_epoch():
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        all_preds.extend(outputs.argmax(1).detach().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return (
        total_loss / len(train_loader.dataset),
        accuracy_score(all_labels, all_preds),
        cohen_kappa_score(
            all_labels, all_preds, weights="quadratic"
        )
    )

def evaluate():
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return (
        total_loss / len(val_loader.dataset),
        accuracy_score(all_labels, all_preds),
        cohen_kappa_score(
            all_labels, all_preds, weights="quadratic"
        )
    )

best_val_qwk = -1.0
history = []

for epoch in range(EPOCHS):
    start = time.time()

    train_loss, train_acc, train_qwk = train_one_epoch()
    val_loss, val_acc, val_qwk = evaluate()

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_acc": train_acc,
        "train_qwk": train_qwk,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "val_qwk": val_qwk
    }
    history.append(record)

    if val_qwk > best_val_qwk:
        best_val_qwk = val_qwk

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_qwk": best_val_qwk,
            "seed": SEED,
            "class_weights": class_weights.cpu(),
            "model_name": "deit_small_patch16_224"
        }, RUN_DIR / "best_checkpoint.pth")

        print("Best checkpoint saved.")

    pd.DataFrame(history).to_csv(
        RUN_DIR / "training_history.csv",
        index=False
    )

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Train QWK: {train_qwk:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f} | "
        f"Val QWK: {val_qwk:.4f} | "
        f"Time: {time.time()-start:.1f}s"
    )

print("\nTraining completed.")
print("Best validation QWK:", best_val_qwk)
print("Saved to:", RUN_DIR)
