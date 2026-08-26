import os
import glob
import csv
import time

import numpy as np
import nibabel as nib

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIG
# ============================================================

DATA_ROOT = r"D:\My Drive\lits_finetuned"

VOLUME_DIRS = [
    os.path.join(DATA_ROOT, "volume_pt1"),
    os.path.join(DATA_ROOT, "volume_pt2"),
    os.path.join(DATA_ROOT, "volume_pt3"),
    os.path.join(DATA_ROOT, "volume_pt4"),
    os.path.join(DATA_ROOT, "volume_pt5"),
]

SEGMENTATION_DIR = os.path.join(
    DATA_ROOT,
    "segmentations"
)

MODEL_PATH = r"C:\lits_project\models\liver_unet_tumor_best.pt"

OUTPUT_DIR = r"C:\lits_project\results\cancer_detection"

CSV_PATH = os.path.join(
    OUTPUT_DIR,
    "cancer_detection_results.csv"
)

MODEL_SIZE = 256
BASE_CHANNELS = 16
NUM_CLASSES = 3

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# U-NET
# ============================================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_channels
            ),

            nn.ReLU(
                inplace=True
            )
        )

    def forward(self, x):

        return self.block(x)


class Down(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.MaxPool2d(2),

            DoubleConv(
                in_channels,
                out_channels
            )
        )

    def forward(self, x):

        return self.block(x)


class Up(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels
    ):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        diff_y = (
            skip.size(2) -
            x.size(2)
        )

        diff_x = (
            skip.size(3) -
            x.size(3)
        )

        if diff_x != 0 or diff_y != 0:

            x = F.pad(
                x,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2
                ]
            )

        x = torch.cat(
            [skip, x],
            dim=1
        )

        return self.conv(x)


class UNet2D(nn.Module):

    def __init__(
        self,
        base=16,
        classes=3
    ):

        super().__init__()

        c1 = base
        c2 = base * 2
        c3 = base * 4
        c4 = base * 8
        c5 = base * 16

        self.e1 = DoubleConv(
            1,
            c1
        )

        self.e2 = Down(
            c1,
            c2
        )

        self.e3 = Down(
            c2,
            c3
        )

        self.e4 = Down(
            c3,
            c4
        )

        self.b = Down(
            c4,
            c5
        )

        self.d4 = Up(
            c5,
            c4,
            c4
        )

        self.d3 = Up(
            c4,
            c3,
            c3
        )

        self.d2 = Up(
            c3,
            c2,
            c2
        )

        self.d1 = Up(
            c2,
            c1,
            c1
        )

        self.out = nn.Conv2d(
            c1,
            classes,
            1
        )

    def forward(self, x):

        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)

        b = self.b(e4)

        d4 = self.d4(b, e4)
        d3 = self.d3(d4, e3)
        d2 = self.d2(d3, e2)
        d1 = self.d1(d2, e1)

        return self.out(d1)


# ============================================================
# FIND VOLUMES
# ============================================================

def find_volumes():

    files = []

    for directory in VOLUME_DIRS:

        if not os.path.isdir(directory):

            continue

        files.extend(
            glob.glob(
                os.path.join(
                    directory,
                    "volume-*.nii"
                )
            )
        )

        files.extend(
            glob.glob(
                os.path.join(
                    directory,
                    "volume-*.nii.gz"
                )
            )
        )

    def case_number(path):

        name = os.path.basename(path)

        name = name.replace(
            "volume-",
            ""
        )

        name = name.replace(
            ".nii.gz",
            ""
        )

        name = name.replace(
            ".nii",
            ""
        )

        return int(name)

    return sorted(
        files,
        key=case_number
    )


# ============================================================
# FIND SEGMENTATION
# ============================================================

def find_segmentation(case_number):

    candidates = [

        os.path.join(
            SEGMENTATION_DIR,
            f"segmentation-{case_number}.nii"
        ),

        os.path.join(
            SEGMENTATION_DIR,
            f"segmentation-{case_number}.nii.gz"
        )
    ]

    for path in candidates:

        if os.path.isfile(path):

            return path

    return None


# ============================================================
# CT NORMALIZATION
# ============================================================

def normalize_ct(image):

    image = image.astype(
        np.float32
    )

    image = np.clip(
        image,
        -200,
        250
    )

    image = (
        image + 200.0
    ) / 450.0

    return image.astype(
        np.float32
    )


# ============================================================
# MODEL INFERENCE
# ============================================================

def predict_volume(
    model,
    volume
):

    # --------------------------------------------------------
    # volume from nibabel:
    # usually H x W x Z
    # --------------------------------------------------------

    volume = normalize_ct(
        volume
    )

    num_slices = volume.shape[2]

    tumor_voxels = 0

    liver_voxels = 0

    tumor_slice_count = 0

    predicted_slices = []

    for start in range(
        0,
        num_slices,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            num_slices
        )

        batch = []

        original_shapes = []

        for z in range(
            start,
            end
        ):

            slice_img = volume[
                :, :,
                z
            ]

            original_shapes.append(
                slice_img.shape
            )

            tensor = torch.from_numpy(
                slice_img
            ).unsqueeze(
                0
            )

            tensor = F.interpolate(
                tensor.unsqueeze(0),
                size=(
                    MODEL_SIZE,
                    MODEL_SIZE
                ),
                mode="bilinear",
                align_corners=False
            ).squeeze(0)

            batch.append(
                tensor
            )

        batch = torch.stack(
            batch
        ).to(
            DEVICE
        )

        with torch.no_grad():

            with torch.amp.autocast(
                "cuda",
                enabled=torch.cuda.is_available()
            ):

                logits = model(
                    batch
                )

            predictions = torch.argmax(
                logits,
                dim=1
            )

        for j in range(
            predictions.shape[0]
        ):

            prediction = predictions[
                j
            ]

            original_shape = (
                original_shapes[j]
            )

            # ------------------------------------------------
            # Return prediction to original CT resolution
            # ------------------------------------------------

            prediction = F.interpolate(
                prediction
                .unsqueeze(0)
                .unsqueeze(0)
                .float(),

                size=original_shape,

                mode="nearest"
            )

            prediction = (
                prediction
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            liver_count = np.sum(
                prediction == 1
            )

            tumor_count = np.sum(
                prediction == 2
            )

            liver_voxels += int(
                liver_count
            )

            tumor_voxels += int(
                tumor_count
            )

            if tumor_count > 0:

                tumor_slice_count += 1

            predicted_slices.append(
                prediction
            )

    return {
        "tumor_voxels": tumor_voxels,
        "liver_voxels": liver_voxels,
        "tumor_slices": tumor_slice_count,
        "predictions": predicted_slices
    }


# ============================================================
# GROUND TRUTH
# ============================================================

def get_ground_truth(
    segmentation_path
):

    seg = nib.load(
        segmentation_path
    ).get_fdata()

    seg = np.asarray(
        seg
    )

    tumor_voxels = int(
        np.sum(
            seg == 2
        )
    )

    liver_voxels = int(
        np.sum(
            seg == 1
        )
    )

    return (
        tumor_voxels,
        liver_voxels
    )


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("=" * 70)
    print("LiTS CASE-LEVEL CANCER DETECTION")
    print("=" * 70)

    print()

    print(
        "Device:",
        DEVICE
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "CUDA:",
            torch.version.cuda
        )

    # ========================================================
    # FIND DATA
    # ========================================================

    volumes = find_volumes()

    print()

    print(
        "CT volumes found:",
        len(volumes)
    )

    if len(volumes) == 0:

        raise RuntimeError(
            "No CT volumes found."
        )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print()

    print(
        "Loading trained model..."
    )

    model = UNet2D(
        base=BASE_CHANNELS,
        classes=NUM_CLASSES
    ).to(
        DEVICE
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if (
        isinstance(
            checkpoint,
            dict
        )
        and "model_state_dict"
        in checkpoint
    ):

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

    else:

        model.load_state_dict(
            checkpoint
        )

    model.eval()

    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch",
            "unknown"
        )
        if isinstance(
            checkpoint,
            dict
        )
        else "unknown"
    )

    print(
        "Validation tumor Dice:",
        checkpoint.get(
            "tumor_dice",
            "unknown"
        )
        if isinstance(
            checkpoint,
            dict
        )
        else "unknown"
    )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # PROCESS CASES
    # ========================================================

    results = []

    start_time = time.time()

    for case_index, volume_path in enumerate(
        volumes,
        start=1
    ):

        filename = os.path.basename(
            volume_path
        )

        case_number = filename.replace(
            "volume-",
            ""
        )

        case_number = case_number.replace(
            ".nii.gz",
            ""
        )

        case_number = case_number.replace(
            ".nii",
            ""
        )

        case_id = (
            f"case_{int(case_number):04d}"
        )

        print()
        print("=" * 70)

        print(
            f"[{case_index}/{len(volumes)}] "
            f"{case_id}"
        )

        print("=" * 70)

        print(
            "CT:",
            volume_path
        )

        # ----------------------------------------------------
        # Load volume
        # ----------------------------------------------------

        ct = nib.load(
            volume_path
        )

        volume = ct.get_fdata(
            dtype=np.float32
        )

        print(
            "Volume shape:",
            volume.shape
        )

        # ----------------------------------------------------
        # Ground truth
        # ----------------------------------------------------

        segmentation_path = (
            find_segmentation(
                int(case_number)
            )
        )

        gt_tumor_voxels = 0
        gt_liver_voxels = 0

        actual_cancer = None

        if segmentation_path:

            print(
                "GT:",
                segmentation_path
            )

            (
                gt_tumor_voxels,
                gt_liver_voxels
            ) = get_ground_truth(
                segmentation_path
            )

            actual_cancer = (
                gt_tumor_voxels > 0
            )

        else:

            print(
                "GT: NOT FOUND"
            )

        # ----------------------------------------------------
        # Inference
        # ----------------------------------------------------

        inference_start = time.time()

        prediction = predict_volume(
            model,
            volume
        )

        inference_time = (
            time.time()
            - inference_start
        )

        predicted_tumor_voxels = (
            prediction[
                "tumor_voxels"
            ]
        )

        predicted_liver_voxels = (
            prediction[
                "liver_voxels"
            ]
        )

        predicted_tumor_slices = (
            prediction[
                "tumor_slices"
            ]
        )

        # ----------------------------------------------------
        # Initial decision
        #
        # IMPORTANT:
        # For now this is only a preliminary threshold.
        # We will optimize it after seeing validation data.
        # ----------------------------------------------------

        predicted_cancer = (
            predicted_tumor_voxels >= 100
        )

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print()

        print(
            "Ground-truth tumor voxels:",
            f"{gt_tumor_voxels:,}"
        )

        print(
            "Predicted tumor voxels:",
            f"{predicted_tumor_voxels:,}"
        )

        print(
            "Predicted tumor slices:",
            predicted_tumor_slices
        )

        print()

        if actual_cancer is not None:

            print(
                "Actual:",
                "CANCER"
                if actual_cancer
                else "NO CANCER"
            )

        print(
            "Prediction:",
            "CANCER"
            if predicted_cancer
            else "NO CANCER"
        )

        if actual_cancer is not None:

            correct = (
                actual_cancer
                == predicted_cancer
            )

            print(
                "Result:",
                "CORRECT"
                if correct
                else "WRONG"
            )

        print(
            f"Time: {inference_time:.1f}s"
        )

        results.append({

            "case": case_id,

            "volume": volume_path,

            "ground_truth_tumor_voxels":
                gt_tumor_voxels,

            "predicted_tumor_voxels":
                predicted_tumor_voxels,

            "ground_truth_cancer":
                (
                    int(actual_cancer)
                    if actual_cancer is not None
                    else ""
                ),

            "predicted_cancer":
                int(predicted_cancer),

            "tumor_slices":
                predicted_tumor_slices,

            "inference_seconds":
                round(
                    inference_time,
                    2
                )
        })

    # ========================================================
    # SAVE CSV
    # ========================================================

    fieldnames = [

        "case",
        "volume",

        "ground_truth_tumor_voxels",
        "predicted_tumor_voxels",

        "ground_truth_cancer",
        "predicted_cancer",

        "tumor_slices",

        "inference_seconds"
    ]

    with open(
        CSV_PATH,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # ========================================================
    # CLASSIFICATION METRICS
    # ========================================================

    evaluated = [
        r for r in results
        if r["ground_truth_cancer"] != ""
    ]

    tp = 0
    tn = 0
    fp = 0
    fn = 0

    for r in evaluated:

        actual = (
            int(
                r["ground_truth_cancer"]
            )
        )

        predicted = (
            int(
                r["predicted_cancer"]
            )
        )

        if actual == 1 and predicted == 1:

            tp += 1

        elif actual == 0 and predicted == 0:

            tn += 1

        elif actual == 0 and predicted == 1:

            fp += 1

        elif actual == 1 and predicted == 0:

            fn += 1

    total = (
        tp + tn + fp + fn
    )

    accuracy = (
        (tp + tn) / total
        if total > 0
        else 0
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0
    )

    f1 = (
        2 * precision * sensitivity
        / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0
    )

    total_time = (
        time.time()
        - start_time
    )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    print()
    print()
    print("=" * 70)
    print("CASE-LEVEL CANCER DETECTION RESULTS")
    print("=" * 70)

    print()

    print(
        "Cases:",
        len(results)
    )

    print(
        "Evaluated:",
        len(evaluated)
    )

    print()

    print(
        "Confusion Matrix"
    )

    print(
        "----------------"
    )

    print(
        f"True Positive  : {tp}"
    )

    print(
        f"True Negative  : {tn}"
    )

    print(
        f"False Positive : {fp}"
    )

    print(
        f"False Negative : {fn}"
    )

    print()

    print(
        "Classification Metrics"
    )

    print(
        "----------------------"
    )

    print(
        f"Accuracy       : {accuracy:.4f}"
    )

    print(
        f"Sensitivity    : {sensitivity:.4f}"
    )

    print(
        f"Specificity    : {specificity:.4f}"
    )

    print(
        f"Precision      : {precision:.4f}"
    )

    print(
        f"F1 Score       : {f1:.4f}"
    )

    print()

    print(
        "Results saved:"
    )

    print(
        CSV_PATH
    )

    print()

    print(
        f"Total time: "
        f"{total_time:.1f}s "
        f"({total_time / 60:.2f} min)"
    )

    print()

    print("=" * 70)
    print("CANCER DETECTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":

    main()