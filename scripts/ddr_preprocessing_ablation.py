from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score,
    mean_absolute_error, f1_score,
    confusion_matrix
)

ROOT = Path.home() / "projects/DR-Grading"
DDR = Path.home() / "Downloads/OIA-DDR_dataset/DDR-dataset"
OUT = ROOT / "results" / "ddr_preprocessing_ablation"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", DEVICE)

# DDR test labels
label_file = DDR / "DR_grading/five_class_labels/test.txt"
records = []

with open(label_file) as f:
    for line in f:
        filename, label = line.strip().split()
        records.append((filename, int(label)))

print("Test images:", len(records))

class DDRDataset(Dataset):
    def __init__(self, records, variant):
        self.records = records
        self.variant = variant

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        filename, label = self.records[idx]

        if self.variant == "current_padded":
            path = DDR / "DR_grading_processed/test" / filename
            image = Image.open(path).convert("RGB")

        else:
            path = DDR / "DR_grading/test" / filename
            image = Image.open(path).convert("RGB")

            if self.variant == "direct_resize":
                image = image.resize(
                    (224, 224), Image.Resampling.LANCZOS
                )

            elif self.variant == "crop_pad":
                arr = np.array(image)
                mask = np.max(arr, axis=2) > 10
                ys, xs = np.where(mask)

                if len(xs):
                    x1, x2 = xs.min(), xs.max() + 1
                    y1, y2 = ys.min(), ys.max() + 1

                    mx = int((x2-x1) * 0.03)
                    my = int((y2-y1) * 0.03)

                    x1 = max(0, x1-mx)
                    y1 = max(0, y1-my)
                    x2 = min(arr.shape[1], x2+mx)
                    y2 = min(arr.shape[0], y2+my)

                    image = image.crop((x1, y1, x2, y2))

                image = ImageOps.pad(
                    image, (224, 224),
                    method=Image.Resampling.LANCZOS,
                    color=(0, 0, 0)
                )

        image = image.resize((224, 224), Image.Resampling.BILINEAR)

        tensor = transforms.ToTensor()(image)
        tensor = transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )(tensor)

        return tensor, label

# Load existing checkpoints
models_to_test = {}

eff = models.efficientnet_b0(weights=None)
eff.classifier[1] = nn.Linear(
    eff.classifier[1].in_features, 5
)

ckpt = torch.load(
    ROOT / "experiments/efficientnet_b0_run2/best_checkpoint.pth",
    map_location="cpu",
    weights_only=False
)
eff.load_state_dict(ckpt["model_state_dict"], strict=True)
models_to_test["EfficientNet-B0"] = eff

deit = timm.create_model(
    "deit_small_patch16_224",
    pretrained=False,
    num_classes=5
)

ckpt = torch.load(
    ROOT / "experiments/deit_small_weighted_run2/best_checkpoint.pth",
    map_location="cpu",
    weights_only=False
)
deit.load_state_dict(ckpt["model_state_dict"], strict=True)
models_to_test["DeiT-S-Weighted"] = deit

for model in models_to_test.values():
    model.to(DEVICE)
    model.eval()

variants = ["current_padded", "direct_resize", "crop_pad"]
results = []

for model_name, model in models_to_test.items():
    for variant in variants:
        print(f"\nEvaluating {model_name} | {variant}")

        dataset = DDRDataset(records, variant)
        loader = DataLoader(
            dataset, batch_size=16,
            shuffle=False, num_workers=0
        )

        y_true, y_pred = [], []
        start = time.time()

        with torch.inference_mode():
            for images, labels in loader:
                images = images.to(DEVICE)
                logits = model(images)
                preds = logits.argmax(dim=1).cpu().numpy()

                y_pred.extend(preds.tolist())
                y_true.extend(labels.numpy().tolist())

        if DEVICE.type == "mps":
            torch.mps.synchronize()

        elapsed = time.time() - start

        row = {
            "model": model_name,
            "preprocessing": variant,
            "n": len(y_true),
            "accuracy": accuracy_score(y_true, y_pred),
            "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
            "mae": mean_absolute_error(y_true, y_pred),
            "macro_f1": f1_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "macro_recall": f1_score(
                y_true, y_pred, average="macro",
                zero_division=0
            ) if False else None,
            "seconds": elapsed
        }

        from sklearn.metrics import recall_score
        row["macro_recall"] = recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )

        results.append(row)

        cm = confusion_matrix(y_true, y_pred, labels=[0,1,2,3,4])
        pd.DataFrame(
            cm,
            index=[f"true_{i}" for i in range(5)],
            columns=[f"pred_{i}" for i in range(5)]
        ).to_csv(OUT / f"{model_name}_{variant}_confusion.csv")

        print(row)
        print("Predicted distribution:", np.bincount(y_pred, minlength=5))

summary = pd.DataFrame(results)
summary.to_csv(OUT / "summary.csv", index=False)

print("\n========== FINAL COMPARISON ==========")
print(summary.to_string(index=False))
print("\nSaved:", OUT)
