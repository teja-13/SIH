import copy
import random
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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"G:\My Drive\lung_model_optimized")

DATASET_DIR = (
    BASE_DIR
    / "The IQ-OTHNCCD lung cancer dataset"
)

OLD_MODEL = (
    BASE_DIR
    / "models"
    / "lung_efficientnet"
    / "efficientnet_b0_best.pt"
)

MODEL_OUTPUT_DIR = (
    BASE_DIR
    / "models"
    / "lung_efficientnet_finetuned"
)

RESULTS_DIR = (
    BASE_DIR
    / "results"
    / "finetuned"
)

MODEL_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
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
# TRAINING SETTINGS
# ============================================================

SEED = 42

IMAGE_SIZE = 224

BATCH_SIZE = 16

EPOCHS = 25

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

PATIENCE = 6

NUM_WORKERS = 0


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True

torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 70)
print("IQ-OTH/NCCD LUNG CANCER — FINE-TUNING")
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


if not OLD_MODEL.exists():

    raise FileNotFoundError(
        f"Existing model not found:\n{OLD_MODEL}"
    )


# ============================================================
# COLLECT IMAGES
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
            f"Class folder not found:\n{folder}"
        )


    files = sorted(

        [
            p

            for p in folder.rglob("*")

            if (
                p.is_file()
                and
                p.suffix.lower()
                in VALID_EXTENSIONS
            )
        ],

        key=lambda p: p.name
    )


    print(
        f"{class_name:12s}: "
        f"{len(files):4d}"
    )


    for path in files:

        samples.append(
            (
                str(path),
                class_index
            )
        )


print(
    "\nTotal:",
    len(samples)
)


# ============================================================
# SPLIT DATASET
# ============================================================

paths = np.array(
    [x[0] for x in samples]
)

labels = np.array(
    [x[1] for x in samples]
)


# ------------------------------------------------------------
# 70% TRAIN / 30% TEMP
# ------------------------------------------------------------

train_paths, temp_paths, train_labels, temp_labels = (
    train_test_split(

        paths,

        labels,

        test_size=0.30,

        random_state=SEED,

        stratify=labels
    )
)


# ------------------------------------------------------------
# 15% VALIDATION / 15% TEST
# ------------------------------------------------------------

val_paths, test_paths, val_labels, test_labels = (
    train_test_split(

        temp_paths,

        temp_labels,

        test_size=0.50,

        random_state=SEED,

        stratify=temp_labels
    )
)


print("\n" + "=" * 70)
print("DATASET SPLIT")
print("=" * 70)

print(
    "Train:",
    len(train_paths)
)

print(
    "Validation:",
    len(val_paths)
)

print(
    "Test:",
    len(test_paths)
)


# ============================================================
# DATASET CLASS
# ============================================================

class LungDataset(Dataset):

    def __init__(
        self,
        paths,
        labels,
        transform=None
    ):

        self.paths = paths

        self.labels = labels

        self.transform = transform


    def __len__(self):

        return len(self.paths)


    def __getitem__(self, index):

        path = self.paths[index]

        label = int(
            self.labels[index]
        )


        image = Image.open(
            path
        ).convert(
            "RGB"
        )


        if self.transform:

            image = self.transform(
                image
            )


        return image, label


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=10
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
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
    ),
])


eval_transform = transforms.Compose([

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
    ),
])


# ============================================================
# DATASETS
# ============================================================

train_dataset = LungDataset(
    train_paths,
    train_labels,
    train_transform
)

val_dataset = LungDataset(
    val_paths,
    val_labels,
    eval_transform
)

test_dataset = LungDataset(
    test_paths,
    test_labels,
    eval_transform
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )
)


val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )
)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=(
        DEVICE.type == "cuda"
    )
)


# ============================================================
# CLASS WEIGHTS
# ============================================================

class_counts = np.bincount(
    train_labels,
    minlength=len(CLASS_NAMES)
)


print("\n" + "=" * 70)
print("TRAIN CLASS DISTRIBUTION")
print("=" * 70)


for i, name in enumerate(
    CLASS_NAMES
):

    print(
        f"{name:12s}: "
        f"{class_counts[i]}"
    )


# Balanced weights

total_train = len(
    train_labels
)

num_classes = len(
    CLASS_NAMES
)


class_weights = (
    total_train
    /
    (
        num_classes
        * class_counts
    )
)


print("\nClass weights:")

for name, weight in zip(
    CLASS_NAMES,
    class_weights
):

    print(
        f"{name:12s}: "
        f"{weight:.4f}"
    )


class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)


# ============================================================
# CREATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING EXISTING EFFICIENTNET-B0")
print("=" * 70)


checkpoint = torch.load(
    OLD_MODEL,
    map_location="cpu"
)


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

    if key.startswith(
        "module."
    ):

        key = key[7:]


    clean_state_dict[
        key
    ] = value


model.load_state_dict(
    clean_state_dict,
    strict=True
)


model = model.to(
    DEVICE
)


print(
    "Existing checkpoint loaded."
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

    optimizer,

    mode="max",

    factor=0.5,

    patience=2
)


# ============================================================
# TRAIN FUNCTION
# ============================================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    predictions = []

    targets = []


    for images, labels in train_loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )


        optimizer.zero_grad(
            set_to_none=True
        )


        outputs = model(
            images
        )


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()


        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )


        optimizer.step()


        running_loss += (
            loss.item()
            * images.size(0)
        )


        preds = torch.argmax(
            outputs,
            dim=1
        )


        predictions.extend(
            preds.detach()
            .cpu()
            .numpy()
        )


        targets.extend(
            labels.detach()
            .cpu()
            .numpy()
        )


    epoch_loss = (
        running_loss
        / len(train_dataset)
    )


    epoch_acc = accuracy_score(
        targets,
        predictions
    )


    epoch_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0
    )


    return (
        epoch_loss,
        epoch_acc,
        epoch_f1
    )


# ============================================================
# VALIDATION FUNCTION
# ============================================================

def evaluate(loader):

    model.eval()

    running_loss = 0.0

    predictions = []

    targets = []


    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )


            outputs = model(
                images
            )


            loss = criterion(
                outputs,
                labels
            )


            running_loss += (
                loss.item()
                * images.size(0)
            )


            preds = torch.argmax(
                outputs,
                dim=1
            )


            predictions.extend(
                preds.cpu().numpy()
            )


            targets.extend(
                labels.cpu().numpy()
            )


    loss_value = (
        running_loss
        / len(loader.dataset)
    )


    accuracy = accuracy_score(
        targets,
        predictions
    )


    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0
    )


    return (
        loss_value,
        accuracy,
        macro_f1,
        targets,
        predictions
    )


# ============================================================
# TRAINING LOOP
# ============================================================

print("\n" + "=" * 70)
print("STARTING FINE-TUNING")
print("=" * 70)


best_score = -1.0

best_state = None

epochs_without_improvement = 0

history = []


for epoch in range(
    1,
    EPOCHS + 1
):

    train_loss, train_acc, train_f1 = (
        train_one_epoch()
    )


    val_loss, val_acc, val_f1, _, _ = (
        evaluate(
            val_loader
        )
    )


    scheduler.step(
        val_f1
    )


    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "train_accuracy": train_acc,

        "train_macro_f1": train_f1,

        "val_loss": val_loss,

        "val_accuracy": val_acc,

        "val_macro_f1": val_f1,

        "learning_rate": current_lr

    })


    print(

        f"Epoch {epoch:02d}/{EPOCHS} | "

        f"Train Loss: {train_loss:.4f} | "

        f"Train Acc: {train_acc * 100:.2f}% | "

        f"Train F1: {train_f1 * 100:.2f}% | "

        f"Val Loss: {val_loss:.4f} | "

        f"Val Acc: {val_acc * 100:.2f}% | "

        f"Val F1: {val_f1 * 100:.2f}% | "

        f"LR: {current_lr:.2e}"

    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_f1 > best_score:

        best_score = val_f1

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0


        checkpoint_out = {

            "model_name":
                "efficientnet_b0",

            "state_dict":
                best_state,

            "class_names":
                CLASS_NAMES,

            "config": {

                "image_size":
                    IMAGE_SIZE,

                "batch_size":
                    BATCH_SIZE,

                "epochs":
                    EPOCHS,

                "learning_rate":
                    LEARNING_RATE,

                "weight_decay":
                    WEIGHT_DECAY,

                "seed":
                    SEED,

                "train_ratio":
                    0.70,

                "val_ratio":
                    0.15,

                "test_ratio":
                    0.15,

                "class_weighted":
                    True,

                "fine_tuned_from":
                    str(OLD_MODEL)

            }

        }


        best_model_path = (
            MODEL_OUTPUT_DIR
            / "efficientnet_b0_finetuned_best.pt"
        )


        torch.save(
            checkpoint_out,
            best_model_path
        )


        print(
            f"  -> NEW BEST MODEL "
            f"(Val Macro F1: "
            f"{best_score * 100:.2f}%)"
        )


    else:

        epochs_without_improvement += 1


    # --------------------------------------------------------
    # EARLY STOPPING
    # --------------------------------------------------------

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print(
            "\nEarly stopping."
        )

        break


# ============================================================
# RESTORE BEST MODEL
# ============================================================

if best_state is None:

    raise RuntimeError(
        "No best model was saved."
    )


model.load_state_dict(
    best_state
)


# ============================================================
# SAVE HISTORY
# ============================================================

history_path = (
    RESULTS_DIR
    / "training_history.csv"
)


with open(
    history_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "epoch,train_loss,train_accuracy,"
        "train_macro_f1,val_loss,val_accuracy,"
        "val_macro_f1,learning_rate\n"
    )


    for row in history:

        f.write(

            f"{row['epoch']},"
            f"{row['train_loss']:.6f},"
            f"{row['train_accuracy']:.6f},"
            f"{row['train_macro_f1']:.6f},"
            f"{row['val_loss']:.6f},"
            f"{row['val_accuracy']:.6f},"
            f"{row['val_macro_f1']:.6f},"
            f"{row['learning_rate']:.10f}\n"

        )


# ============================================================
# FINAL TEST
# ============================================================

print("\n" + "=" * 70)
print("FINAL INDEPENDENT TEST")
print("=" * 70)


test_loss, test_acc, test_f1, y_true, y_pred = (
    evaluate(
        test_loader
    )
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


print(
    f"Test Accuracy     : "
    f"{test_acc * 100:.2f}%"
)


print(
    f"Weighted Precision : "
    f"{precision * 100:.2f}%"
)


print(
    f"Weighted Recall    : "
    f"{recall * 100:.2f}%"
)


print(
    f"Weighted F1        : "
    f"{weighted_f1 * 100:.2f}%"
)


print(
    f"Macro Precision    : "
    f"{macro_precision * 100:.2f}%"
)


print(
    f"Macro Recall       : "
    f"{macro_recall * 100:.2f}%"
)


print(
    f"Macro F1           : "
    f"{macro_f1 * 100:.2f}%"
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


print("\n" + "=" * 70)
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


for i, name in enumerate(
    CLASS_NAMES
):

    print(

        f"{name:15s}"
        f"{cm[i, 0]:12d}"
        f"{cm[i, 1]:12d}"
        f"{cm[i, 2]:12d}"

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


print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)

print(report)


# ============================================================
# SAVE RESULTS
# ============================================================

np.save(
    RESULTS_DIR
    / "confusion_matrix.npy",
    cm
)


with open(
    RESULTS_DIR
    / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(report)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

predictions_file = (
    RESULTS_DIR
    / "test_predictions.csv"
)


with open(

    predictions_file,

    "w",

    encoding="utf-8"
) as f:

    f.write(
        "filename,actual,predicted\n"
    )


    for path, actual, predicted in zip(

        test_paths,

        y_true,

        y_pred

    ):

        f.write(

            f'"{Path(path).name}",'
            f'"{CLASS_NAMES[actual]}",'
            f'"{CLASS_NAMES[predicted]}"\n'

        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINE-TUNING COMPLETE")
print("=" * 70)


print(
    "Best model:"
)

print(
    MODEL_OUTPUT_DIR
    / "efficientnet_b0_finetuned_best.pt"
)


print(
    "\nTraining history:"
)

print(
    history_path
)


print(
    "\nConfusion matrix:"
)

print(
    RESULTS_DIR
    / "confusion_matrix.npy"
)


print(
    "\nClassification report:"
)

print(
    RESULTS_DIR
    / "classification_report.txt"
)


print(
    "\nTest predictions:"
)

print(
    predictions_file
)


print("=" * 70)