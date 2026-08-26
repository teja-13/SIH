import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(r"G:\My Drive\lung_model_optimized")

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "lung_efficientnet_finetuned"
    / "efficientnet_b0_finetuned_best.pt"
)


# ============================================================
# CLASSES
# ============================================================

CLASS_NAMES = [
    "benign",
    "malignant",
    "normal",
]


# ============================================================
# CHECK IMAGE ARGUMENT
# ============================================================

if len(sys.argv) != 2:

    print(
        'Usage:\n'
        'python .\\sripts\\predict_lung.py "IMAGE_PATH"'
    )

    sys.exit(1)


IMAGE_PATH = Path(
    sys.argv[1]
)


if not IMAGE_PATH.exists():

    raise FileNotFoundError(
        f"Image not found:\n{IMAGE_PATH}"
    )


if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)


IMAGE_SIZE = checkpoint.get(
    "config",
    {}
).get(
    "image_size",
    224
)


# ============================================================
# CREATE MODEL
# ============================================================

model = models.efficientnet_b0(
    weights=None
)


model.classifier[1] = nn.Linear(
    model.classifier[1].in_features,
    len(CLASS_NAMES)
)


state_dict = checkpoint[
    "state_dict"
]


clean_state_dict = {}

for key, value in state_dict.items():

    if key.startswith("module."):

        key = key[7:]

    clean_state_dict[key] = value


model.load_state_dict(
    clean_state_dict,
    strict=True
)


model = model.to(
    DEVICE
)

model.eval()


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
# LOAD IMAGE
# ============================================================

image = Image.open(
    IMAGE_PATH
).convert(
    "RGB"
)


image_tensor = transform(
    image
).unsqueeze(0)


image_tensor = image_tensor.to(
    DEVICE
)


# ============================================================
# PREDICTION
# ============================================================

with torch.inference_mode():

    output = model(
        image_tensor
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )[0]


prediction_index = int(
    torch.argmax(
        probabilities
    ).item()
)


prediction = CLASS_NAMES[
    prediction_index
]


confidence = float(
    probabilities[
        prediction_index
    ].item()
)


# ============================================================
# OUTPUT
# ============================================================

print()
print("=" * 70)
print("LUNG CT PREDICTION")
print("=" * 70)

print(
    "Image:",
    IMAGE_PATH
)

print(
    "Device:",
    DEVICE
)

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print()
print(
    "Prediction:",
    prediction.upper()
)

print(
    f"Confidence: "
    f"{confidence * 100:.2f}%"
)

print()
print("Class probabilities:")

for class_name, probability in zip(
    CLASS_NAMES,
    probabilities.cpu().numpy()
):

    print(
        f"{class_name:10s}: "
        f"{probability * 100:.2f}%"
    )

print("=" * 70)