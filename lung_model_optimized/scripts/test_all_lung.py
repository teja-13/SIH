import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision import models, transforms


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"G:\My Drive\lung_model_optimized")

DATASET_DIR = (
    BASE_DIR / "The IQ-OTHNCCD lung cancer dataset"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "lung_efficientnet_finetuned"
    / "efficientnet_b0_finetuned_best.pt"
)

OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "finetuned_full_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CLASSES
# ============================================================

CLASS_NAMES = [
    "benign",
    "malignant",
    "normal",
]

CLASS_FOLDERS = {
    "benign": "Bengin cases",
    "malignant": "Malignant cases",
    "normal": "Normal cases",
}


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("FULL IQ-OTH/NCCD LUNG MODEL TEST")
print("=" * 70)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )
    print(
        "CUDA:",
        torch.version.cuda
    )


# ============================================================
# CHECK FILES
# ============================================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_DIR}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Fine-tuned model not found:\n{MODEL_PATH}"
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING FINE-TUNED MODEL")
print("=" * 70)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

print(
    "Model:",
    checkpoint.get("model_name")
)

print(
    "Classes:",
    checkpoint.get("class_names")
)

config = checkpoint.get(
    "config",
    {}
)

IMAGE_SIZE = config.get(
    "image_size",
    224
)

print(
    "Image size:",
    IMAGE_SIZE
)


# ============================================================
# LOAD EFFICIENTNET-B0
# ============================================================

model = models.efficientnet_b0(
    weights=None
)

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(CLASS_NAMES)
)


state_dict = checkpoint["state_dict"]

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):
        key = key[7:]

    clean_state_dict[key] = value


model.load_state_dict(
    clean_state_dict,
    strict=True
)

model = model.to(DEVICE)

model.eval()

print("Model loaded successfully.")


# ============================================================
# PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# COLLECT ALL IMAGES
# ============================================================

print("\n" + "=" * 70)
print("SCANNING DATASET")
print("=" * 70)

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

samples = []

for class_index, class_name in enumerate(
    CLASS_NAMES
):

    folder = (
        DATASET_DIR
        / CLASS_FOLDERS[class_name]
    )

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder not found:\n{folder}"
        )

    image_files = sorted(
        [
            p
            for p in folder.rglob("*")
            if (
                p.is_file()
                and p.suffix.lower()
                in VALID_EXTENSIONS
            )
        ],
        key=lambda p: p.name
    )

    print(
        f"{class_name:12s}: "
        f"{len(image_files):4d}"
    )

    for image_path in image_files:

        samples.append(
            (
                image_path,
                class_index,
                class_name
            )
        )


print(
    "\nTotal images:",
    len(samples)
)


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("RUNNING FULL DATASET PREDICTION")
print("=" * 70)

y_true = []

y_pred = []

results = []


with torch.inference_mode():

    for count, (
        image_path,
        actual_index,
        actual_class
    ) in enumerate(
        samples,
        start=1
    ):

        try:

            image = Image.open(
                image_path
            ).convert("RGB")

            image_tensor = transform(
                image
            ).unsqueeze(0)

            image_tensor = image_tensor.to(
                DEVICE,
                non_blocking=True
            )

            output = model(
                image_tensor
            )

            probabilities = torch.softmax(
                output,
                dim=1
            )[0]

            prediction = int(
                torch.argmax(
                    probabilities
                ).item()
            )

            confidence = float(
                probabilities[
                    prediction
                ].item()
            )

            predicted_class = (
                CLASS_NAMES[prediction]
            )

            correct = (
                prediction
                == actual_index
            )

            y_true.append(
                actual_index
            )

            y_pred.append(
                prediction
            )

            results.append({

                "filename":
                    image_path.name,

                "actual":
                    actual_class,

                "predicted":
                    predicted_class,

                "confidence":
                    confidence,

                "correct":
                    correct

            })

            status = (
                "OK"
                if correct
                else "WRONG"
            )

            print(
                f"[{count:4d}/{len(samples):4d}] "
                f"{actual_class:10s} -> "
                f"{predicted_class:10s} "
                f"{confidence * 100:6.2f}% "
                f"{status}"
            )

        except Exception as exc:

            print(
                f"[{count:4d}/{len(samples):4d}] "
                f"{image_path.name} "
                f"ERROR: {exc}"
            )


# ============================================================
# NUMPY
# ============================================================

y_true = np.asarray(
    y_true
)

y_pred = np.asarray(
    y_pred
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2]
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)


# ============================================================
# CLASS ACCURACY
# ============================================================

class_accuracy = {}

for class_index, class_name in enumerate(
    CLASS_NAMES
):

    mask = (
        y_true
        == class_index
    )

    if np.sum(mask) == 0:
        class_acc = 0.0
    else:
        class_acc = np.mean(
            y_pred[mask]
            == class_index
        )

    class_accuracy[
        class_name
    ] = class_acc


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = (
    OUTPUT_DIR
    / "all_lung_predictions.csv"
)

with open(
    prediction_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "filename",
            "actual",
            "predicted",
            "confidence",
            "correct"
        ]
    )

    writer.writeheader()

    writer.writerows(
        results
    )


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

confusion_file = (
    OUTPUT_DIR
    / "confusion_matrix.npy"
)

np.save(
    confusion_file,
    cm
)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_file = (
    OUTPUT_DIR
    / "classification_report.txt"
)

with open(
    report_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        report
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_file = (
    OUTPUT_DIR
    / "evaluation_summary.txt"
)

correct_count = int(
    np.sum(
        y_true == y_pred
    )
)

incorrect_count = (
    len(y_true)
    - correct_count
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "FULL IQ-OTH/NCCD LUNG MODEL EVALUATION\n"
    )

    file.write(
        "=" * 60 + "\n"
    )

    file.write(
        f"Total images : {len(y_true)}\n"
    )

    file.write(
        f"Correct      : {correct_count}\n"
    )

    file.write(
        f"Incorrect    : {incorrect_count}\n"
    )

    file.write(
        f"Accuracy     : {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Precision    : {precision * 100:.2f}%\n"
    )

    file.write(
        f"Recall       : {recall * 100:.2f}%\n"
    )

    file.write(
        f"Weighted F1  : {weighted_f1 * 100:.2f}%\n"
    )

    file.write(
        f"Macro F1     : {macro_f1 * 100:.2f}%\n"
    )

    file.write(
        f"Macro Precision: {macro_precision * 100:.2f}%\n"
    )

    file.write(
        f"Macro Recall   : {macro_recall * 100:.2f}%\n"
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n")

print("=" * 70)
print("FINAL FULL DATASET RESULTS")
print("=" * 70)

print(
    f"Total images : {len(y_true)}"
)

print(
    f"Correct      : {correct_count}"
)

print(
    f"Incorrect    : {incorrect_count}"
)

print(
    f"Accuracy     : {accuracy * 100:.2f}%"
)

print(
    f"Precision    : {precision * 100:.2f}%"
)

print(
    f"Recall       : {recall * 100:.2f}%"
)

print(
    f"Weighted F1  : {weighted_f1 * 100:.2f}%"
)

print(
    f"Macro F1     : {macro_f1 * 100:.2f}%"
)


# ============================================================
# CLASS-WISE ACCURACY
# ============================================================

print("\n")

print("=" * 70)
print("CLASS-WISE ACCURACY")
print("=" * 70)

for class_name in CLASS_NAMES:

    print(
        f"{class_name:12s}: "
        f"{class_accuracy[class_name] * 100:.2f}%"
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n")

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)

print(
    "Rows = Actual"
)

print(
    "Columns = Predicted"
)

print(
    f"{'':15s}"
    f"{'benign':12s}"
    f"{'malignant':12s}"
    f"{'normal':12s}"
)

for i, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_name:15s}"
        f"{cm[i, 0]:12d}"
        f"{cm[i, 1]:12d}"
        f"{cm[i, 2]:12d}"
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n")

print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(report)


# ============================================================
# OUTPUT FILES
# ============================================================

print("=" * 70)
print("OUTPUT FILES")
print("=" * 70)

print(
    "Predictions:"
)

print(
    prediction_file
)

print(
    "\nConfusion matrix:"
)

print(
    confusion_file
)

print(
    "\nClassification report:"
)

print(
    report_file
)

print(
    "\nSummary:"
)

print(
    summary_file
)

print("=" * 70)
print("FULL DATASET TEST COMPLETE")
print("=" * 70) 