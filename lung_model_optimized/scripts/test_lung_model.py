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
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"G:\My Drive\lung_model_optimized")

DATASET_DIR = (
    BASE_DIR
    / "The IQ-OTHNCCD lung cancer dataset"
)

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "lung_efficientnet"
    / "efficientnet_b0_best.pt"
)

OUTPUT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CLASS CONFIGURATION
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
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("IQ-OTH/NCCD LUNG CANCER MODEL TEST")
print("=" * 70)

print(
    f"Device: {DEVICE}"
)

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
# CHECK PATHS
# ============================================================

if not DATASET_DIR.exists():

    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET_DIR}"
    )


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"\nModel not found:\n{MODEL_PATH}"
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("\n" + "=" * 70)
print("LOADING CHECKPOINT")
print("=" * 70)


checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)


print(
    "Model:",
    checkpoint.get(
        "model_name",
        "unknown"
    )
)


checkpoint_classes = checkpoint.get(
    "class_names",
    CLASS_NAMES
)


print(
    "Checkpoint classes:",
    checkpoint_classes
)


checkpoint_config = checkpoint.get(
    "config",
    {}
)


image_size = checkpoint_config.get(
    "image_size",
    224
)


print(
    "Image size:",
    image_size
)


if checkpoint_classes != CLASS_NAMES:

    print(
        "\nWARNING:"
    )

    print(
        "Checkpoint class order:",
        checkpoint_classes
    )

    print(
        "Script class order:",
        CLASS_NAMES
    )

    raise RuntimeError(
        "Class ordering mismatch."
    )


state_dict = checkpoint["state_dict"]


# ============================================================
# REMOVE DATAPARALLEL PREFIX
# ============================================================

clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):

        key = key[7:]

    clean_state_dict[key] = value


state_dict = clean_state_dict


# ============================================================
# DETECT ACTUAL INPUT CHANNELS
# ============================================================

print("\n" + "=" * 70)
print("CHECKING MODEL ARCHITECTURE")
print("=" * 70)


first_conv_key = "features.0.0.weight"


if first_conv_key not in state_dict:

    raise RuntimeError(
        f"Could not find {first_conv_key} "
        "in checkpoint."
    )


first_conv_shape = (
    state_dict[first_conv_key].shape
)


input_channels = (
    first_conv_shape[1]
)


print(
    "First convolution:",
    first_conv_key
)

print(
    "First convolution shape:",
    tuple(first_conv_shape)
)

print(
    "Actual input channels:",
    input_channels
)


if input_channels == 3:

    print(
        "Input mode: RGB"
    )

elif input_channels == 1:

    print(
        "Input mode: GRAYSCALE"
    )

else:

    raise RuntimeError(
        f"Unsupported input channels: "
        f"{input_channels}"
    )


# ============================================================
# CREATE EFFICIENTNET-B0
# ============================================================

print("\n" + "=" * 70)
print("CREATING EFFICIENTNET-B0")
print("=" * 70)


model = models.efficientnet_b0(
    weights=None
)


# ============================================================
# CLASSIFIER
# ============================================================

model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(CLASS_NAMES)
)


# ============================================================
# LOAD STATE DICT
# ============================================================

print(
    "Loading checkpoint weights..."
)


try:

    model.load_state_dict(
        state_dict,
        strict=True
    )

except RuntimeError as exc:

    print(
        "\nSTRICT LOAD FAILED:"
    )

    print(exc)

    raise


print(
    "Model weights loaded successfully."
)


# ============================================================
# MOVE MODEL TO DEVICE
# ============================================================

model = model.to(
    DEVICE
)

model.eval()


# ============================================================
# PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("CONFIGURING PREPROCESSING")
print("=" * 70)


if input_channels == 3:

    print(
        "Using RGB preprocessing."
    )

    transform = transforms.Compose([

        transforms.Resize(
            (image_size, image_size)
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


elif input_channels == 1:

    print(
        "Using grayscale preprocessing."
    )

    transform = transforms.Compose([

        transforms.Grayscale(
            num_output_channels=1
        ),

        transforms.Resize(
            (image_size, image_size)
        ),

        transforms.ToTensor(),

        transforms.Normalize(

            mean=[0.5],

            std=[0.5]
        )
    ])


# ============================================================
# FIND DATASET IMAGES
# ============================================================

print("\n" + "=" * 70)
print("SCANNING DATASET")
print("=" * 70)


VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


all_images = []


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    class_folder = (
        DATASET_DIR
        / CLASS_FOLDERS[class_name]
    )


    if not class_folder.exists():

        raise FileNotFoundError(
            f"\nClass folder not found:\n"
            f"{class_folder}"
        )


    image_files = sorted(

        [

            path

            for path in class_folder.rglob("*")

            if (

                path.is_file()

                and

                path.suffix.lower()
                in VALID_EXTENSIONS
            )

        ],

        key=lambda p: p.name
    )


    print(
        f"{class_name:12s}: "
        f"{len(image_files):4d} images"
    )


    for image_path in image_files:

        all_images.append(

            (
                image_path,
                class_index,
                class_name
            )

        )


print(
    "\nTotal images:",
    len(all_images)
)


EXPECTED_TOTAL = 1097


if len(all_images) != EXPECTED_TOTAL:

    print(
        "\nWARNING:"
    )

    print(
        f"Expected approximately "
        f"{EXPECTED_TOTAL} images."
    )

    print(
        f"Found {len(all_images)}."
    )


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("STARTING PREDICTION")
print("=" * 70)


y_true = []

y_pred = []

results = []


for count, (
    image_path,
    actual_index,
    actual_class
) in enumerate(
    all_images,
    start=1
):

    try:

        # ----------------------------------------------------
        # LOAD IMAGE
        # ----------------------------------------------------

        image = Image.open(
            image_path
        )


        # ----------------------------------------------------
        # CONVERT TO CORRECT CHANNEL FORMAT
        # ----------------------------------------------------

        if input_channels == 3:

            image = image.convert(
                "RGB"
            )

        else:

            image = image.convert(
                "L"
            )


        # ----------------------------------------------------
        # TRANSFORM
        # ----------------------------------------------------

        image_tensor = transform(
            image
        ).unsqueeze(0)


        image_tensor = image_tensor.to(
            DEVICE
        )


        # ----------------------------------------------------
        # MODEL INFERENCE
        # ----------------------------------------------------

        with torch.inference_mode():

            output = model(
                image_tensor
            )


            probabilities = (
                torch.softmax(
                    output,
                    dim=1
                )[0]
            )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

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
            CLASS_NAMES[
                prediction
            ]
        )


        correct = (
            prediction
            == actual_index
        )


        # ----------------------------------------------------
        # SAVE METRICS
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # TERMINAL OUTPUT
        # ----------------------------------------------------

        status = (
            "OK"
            if correct
            else "WRONG"
        )


        print(

            f"[{count:4d}/"
            f"{len(all_images):4d}] "

            f"{actual_class:10s} -> "

            f"{predicted_class:10s} "

            f"{confidence * 100:6.2f}% "

            f"{status}"

        )


    except Exception as exc:

        print(

            f"[{count:4d}/"
            f"{len(all_images):4d}] "

            f"{image_path.name} "

            f"ERROR: {exc}"

        )


# ============================================================
# CONVERT RESULTS
# ============================================================

y_true = np.asarray(
    y_true
)

y_pred = np.asarray(
    y_pred
)


if len(y_true) == 0:

    raise RuntimeError(
        "No images were successfully "
        "processed."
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

    labels=[
        0,
        1,
        2
    ]

)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(

    y_true,

    y_pred,

    labels=[
        0,
        1,
        2
    ],

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0

)


# ============================================================
# CLASS-WISE ACCURACY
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

        class_acc = float(
            np.mean(
                y_pred[mask]
                == class_index
            )
        )


    class_accuracy[
        class_name
    ] = class_acc


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = (
    OUTPUT_DIR
    / "lung_predictions_corrected.csv"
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
    / "confusion_matrix_corrected.npy"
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
    / "classification_report_corrected.txt"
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
# FINAL RESULTS
# ============================================================

correct_count = int(
    np.sum(
        y_true == y_pred
    )
)


incorrect_count = (
    len(y_true)
    - correct_count
)


print("\n")

print("=" * 70)
print("FINAL LUNG MODEL RESULTS")
print("=" * 70)


print(
    f"Total images : "
    f"{len(y_true)}"
)


print(
    f"Correct      : "
    f"{correct_count}"
)


print(
    f"Incorrect    : "
    f"{incorrect_count}"
)


print(
    f"Accuracy     : "
    f"{accuracy * 100:.2f}%"
)


print(
    f"Precision    : "
    f"{precision * 100:.2f}%"
)


print(
    f"Recall       : "
    f"{recall * 100:.2f}%"
)


print(
    f"Weighted F1  : "
    f"{weighted_f1 * 100:.2f}%"
)


print(
    f"Macro F1     : "
    f"{macro_f1 * 100:.2f}%"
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


print(
    report
)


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


print("=" * 70)
print("COMPLETE LUNG DATASET TEST FINISHED")
print("=" * 70)