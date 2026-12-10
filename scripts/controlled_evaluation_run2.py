from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm

from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/experiment_metadata_verified.csv"
OUTPUT = ROOT / "results/controlled_run2"

CHECKPOINTS = {
    "EfficientNet-B0": (
        ROOT / "experiments/efficientnet_b0_run2/best_checkpoint.pth"
    ),
    "DeiT-S-Weighted": (
        ROOT / "experiments/deit_small_weighted_run2/best_checkpoint.pth"
    ),
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

BATCH_SIZE = 16
NUM_CLASSES = 5
CLASS_NAMES = [str(i) for i in range(NUM_CLASSES)]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class DRDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = Path(row["image_path"])

        try:
            image = Image.open(path).convert("RGB")
            image = transform(image)
        except Exception as exc:
            raise RuntimeError(f"Image loading failed: {path}") from exc

        return image, int(row["label"]), str(path)


def load_model(name, checkpoint_path):
    if name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            NUM_CLASSES,
        )
    else:
        model = timm.create_model(
            "deit_small_patch16_224",
            pretrained=False,
            num_classes=NUM_CLASSES,
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.to(DEVICE)
    model.eval()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print(
        f"\nLoaded {name} | "
        f"Best epoch: {checkpoint['epoch']} | "
        f"Validation QWK: {checkpoint['best_val_qwk']:.6f} | "
        f"Parameters: {parameter_count:,}"
    )

    return model


def calculate_ece(y_true, probabilities, bins=15):
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == y_true).astype(float)

    boundaries = np.linspace(0, 1, bins + 1)
    ece = 0.0

    for i in range(bins):
        if i == bins - 1:
            mask = (
                (confidence >= boundaries[i]) &
                (confidence <= boundaries[i + 1])
            )
        else:
            mask = (
                (confidence >= boundaries[i]) &
                (confidence < boundaries[i + 1])
            )

        if mask.any():
            ece += mask.mean() * abs(
                correctness[mask].mean() -
                confidence[mask].mean()
            )

    return float(ece)


def evaluate(model, dataframe, model_name, dataset_name):
    loader = DataLoader(
        DRDataset(dataframe),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    all_labels = []
    all_probabilities = []
    all_paths = []

    if DEVICE.type == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)

            all_labels.extend(labels.numpy().tolist())
            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )
            all_paths.extend(paths)

    if DEVICE.type == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    y_true = np.asarray(all_labels, dtype=int)
    probabilities = np.asarray(all_probabilities)
    predictions = probabilities.argmax(axis=1)

    try:
        auc = roc_auc_score(
            y_true,
            probabilities,
            labels=np.arange(NUM_CLASSES),
            multi_class="ovr",
            average="macro",
        )
    except ValueError:
        auc = float("nan")

    metrics = {
        "model": model_name,
        "dataset": dataset_name,
        "n_images": len(y_true),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "qwk": float(cohen_kappa_score(
            y_true, predictions, weights="quadratic"
        )),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "macro_precision": float(precision_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_auc_ovr": float(auc),
        "ece": calculate_ece(y_true, probabilities),
        "inference_seconds": float(elapsed),
    }

    safe_model = (
        model_name.lower().replace("-", "").replace(" ", "_")
    )
    safe_dataset = dataset_name.lower().replace("-", "_")
    prefix = f"{safe_model}_{safe_dataset}"

    prediction_df = pd.DataFrame({
        "image_path": all_paths,
        "true_label": y_true,
        "predicted_label": predictions,
        "confidence": probabilities.max(axis=1),
    })

    for i in range(NUM_CLASSES):
        prediction_df[f"prob_class_{i}"] = probabilities[:, i]

    prediction_df.to_csv(
        OUTPUT / f"{prefix}_predictions.csv",
        index=False,
    )

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=np.arange(NUM_CLASSES),
    )

    pd.DataFrame(
        cm,
        index=[f"true_{i}" for i in range(NUM_CLASSES)],
        columns=[f"pred_{i}" for i in range(NUM_CLASSES)],
    ).to_csv(OUTPUT / f"{prefix}_confusion_matrix.csv")

    report = classification_report(
        y_true,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT / f"{prefix}_class_report.csv"
    )

    print(f"\n{model_name} | {dataset_name}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")

    return metrics


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)

    df = pd.read_csv(METADATA)

    expected = {
        "APTOS": ("test", 366),
        "Messidor-2": ("external_test", 1744),
        "IDRiD": ("test", 103),
        "DDR": ("test", 3759),
    }

    subsets = {}

    print("Device:", DEVICE)
    print("\nDataset verification:")

    for dataset_name, (split_name, expected_count) in expected.items():
        subset = df[
            (df["dataset"] == dataset_name) &
            (df["split"] == split_name)
        ].copy()

        if len(subset) != expected_count:
            raise RuntimeError(
                f"{dataset_name}: expected {expected_count}, "
                f"found {len(subset)}"
            )

        if not subset["label"].isin(range(NUM_CLASSES)).all():
            raise RuntimeError(
                f"{dataset_name}: labels outside 0-4"
            )

        missing = [
            p for p in subset["image_path"]
            if not Path(p).is_file()
        ]

        if missing:
            raise RuntimeError(
                f"{dataset_name}: {len(missing)} missing images"
            )

        subsets[dataset_name] = subset
        print(
            f"{dataset_name}: {len(subset)} images | "
            f"split={split_name} | paths verified"
        )

    all_results = []

    for model_name, checkpoint_path in CHECKPOINTS.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        model = load_model(model_name, checkpoint_path)

        for dataset_name, subset in subsets.items():
            result = evaluate(
                model,
                subset,
                model_name,
                dataset_name,
            )
            all_results.append(result)

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT / "controlled_run2_results.csv",
        index=False,
    )

    (OUTPUT / "controlled_run2_results.json").write_text(
        json.dumps(
            all_results,
            indent=2,
            allow_nan=True,
        )
    )

    print("\n========== FINAL RESULTS ==========")
    print(results_df.to_string(index=False))
    print("\nSaved in:", OUTPUT)


if __name__ == "__main__":
    main()
