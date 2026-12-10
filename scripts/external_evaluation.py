from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    mean_absolute_error,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize
import timm

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/experiment_metadata_verified.csv"
OUTPUT = ROOT / "results"

CHECKPOINTS = {
    "EfficientNet-B0": ROOT / "experiments/efficientnet_b0_run2/best_checkpoint.pth",
    "DeiT-S": ROOT / "experiments/deit_small_run1/best_checkpoint.pth",
}

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
BATCH_SIZE = 16
NUM_CLASSES = 5

torch.set_grad_enabled(False)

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
            raise RuntimeError(
                f"Image loading failed: {path}"
            ) from exc

        return image, int(row["label"]), str(path)


def load_model(name, checkpoint_path):
    if name == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, NUM_CLASSES
        )
    elif name == "DeiT-S":
        model = timm.create_model(
            "deit_small_patch16_224",
            pretrained=False,
            num_classes=NUM_CLASSES,
        )
    else:
        raise ValueError(name)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE)
    model.eval()

    print(
        f"{name}: checkpoint loaded | "
        f"epoch={checkpoint.get('epoch', 'N/A')} | "
        f"device={DEVICE}"
    )
    return model


def expected_calibration_error(y_true, probabilities, bins=15):
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == y_true).astype(float)

    ece = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)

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


def calculate_metrics(y_true, probabilities):
    predictions = probabilities.argmax(axis=1)

    try:
        binary_labels = label_binarize(
            y_true, classes=np.arange(NUM_CLASSES)
        )
        auc = roc_auc_score(
            binary_labels,
            probabilities,
            average="macro",
        )
    except ValueError:
        auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "qwk": float(cohen_kappa_score(
            y_true, predictions, weights="quadratic"
        )),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "macro_f1": float(f1_score(
            y_true, predictions, average="macro", zero_division=0
        )),
        "macro_auc_ovr": float(auc),
        "ece": expected_calibration_error(y_true, probabilities),
    }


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

    start = time.perf_counter()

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

    metrics = calculate_metrics(y_true, probabilities)
    metrics.update({
        "model": model_name,
        "dataset": dataset_name,
        "n_images": len(y_true),
        "inference_seconds": float(elapsed),
        "milliseconds_per_image": float(
            elapsed * 1000 / len(y_true)
        ),
    })

    prediction_df = pd.DataFrame({
        "image_path": all_paths,
        "true_label": y_true,
        "predicted_label": predictions,
        "confidence": probabilities.max(axis=1),
    })

    for class_index in range(NUM_CLASSES):
        prediction_df[f"prob_class_{class_index}"] = (
            probabilities[:, class_index]
        )

    prefix = f"{model_name.lower().replace('-', '').replace(' ', '_')}_{dataset_name.lower().replace('-', '_')}"

    prediction_df.to_csv(
        OUTPUT / f"{prefix}_predictions.csv",
        index=False,
    )

    cm = confusion_matrix(
        y_true, predictions, labels=np.arange(NUM_CLASSES)
    )
    pd.DataFrame(
        cm,
        index=[f"true_{i}" for i in range(NUM_CLASSES)],
        columns=[f"pred_{i}" for i in range(NUM_CLASSES)],
    ).to_csv(OUTPUT / f"{prefix}_confusion_matrix.csv")

    print(f"\n{model_name} | {dataset_name}")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")

    return metrics


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(METADATA)
    external = df[df["dataset"].isin(
        ["Messidor-2", "IDRiD", "DDR"]
    )].copy()

    expected = {
        "Messidor-2": 1744,
        "IDRiD": 103,
        "DDR": 3759,
    }

    print("Device:", DEVICE)
    print("External dataset counts:")
    print(external.groupby("dataset").size().to_string())

    for dataset_name, count in expected.items():
        subset = external[external["dataset"] == dataset_name]

        if len(subset) != count:
            raise RuntimeError(
                f"{dataset_name}: expected {count}, found {len(subset)}"
            )

        if not subset["image_path"].map(
            lambda p: Path(p).is_file()
        ).all():
            raise RuntimeError(
                f"{dataset_name}: missing image paths"
            )

        if set(subset["label"].unique()) != set(range(NUM_CLASSES)):
            raise RuntimeError(
                f"{dataset_name}: unexpected class labels"
            )

    all_results = []

    for model_name, checkpoint_path in CHECKPOINTS.items():
        model = load_model(model_name, checkpoint_path)

        for dataset_name in ["Messidor-2", "IDRiD", "DDR"]:
            subset = external[
                external["dataset"] == dataset_name
            ]

            result = evaluate(
                model, subset, model_name, dataset_name
            )
            all_results.append(result)

        del model

        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(
        OUTPUT / "external_validation_results.csv",
        index=False,
    )

    (OUTPUT / "external_validation_results.json").write_text(
        json.dumps(all_results, indent=2, allow_nan=True)
    )

    print("\n========== FINAL RESULTS ==========")
    print(results_df.to_string(index=False))
    print("\nSaved in:", OUTPUT)


if __name__ == "__main__":
    main()
