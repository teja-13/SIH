import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIG
# ============================================================

CT_PATH = r"D:\My Drive\lits_finetuned\volume_pt4\volume-31.nii"

MODEL_PATH = r"C:\lits_project\models\liver_unet_tumor_best.pt"

OUTPUT_DIR = r"C:\lits_project\results\cancer_detection"

PREDICTION_PATH = os.path.join(
    OUTPUT_DIR,
    "volume-31_tumor_prediction.nii.gz"
)

MODEL_SIZE = 256
BASE_CHANNELS = 16
NUM_CLASSES = 3
BATCH_SIZE = 32

# LOCKED FROM YOUR VALIDATION ANALYSIS
TUMOR_THRESHOLD = 61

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
            skip.size(2)
            - x.size(2)
        )

        diff_x = (
            skip.size(3)
            - x.size(3)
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

        self.e1 = DoubleConv(1, c1)
        self.e2 = Down(c1, c2)
        self.e3 = Down(c2, c3)
        self.e4 = Down(c3, c4)

        self.b = Down(c4, c5)

        self.d4 = Up(c5, c4, c4)
        self.d3 = Up(c4, c3, c3)
        self.d2 = Up(c3, c2, c2)
        self.d1 = Up(c2, c1, c1)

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
# NORMALIZATION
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
# MAIN
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("=" * 70)
    print("SINGLE CT CANCER PREDICTION")
    print("=" * 70)

    print()
    print("CT input:")
    print(CT_PATH)

    print()
    print("Device:", DEVICE)

    if not os.path.isfile(CT_PATH):

        raise FileNotFoundError(
            f"CT file not found:\n{CT_PATH}"
        )

    if not os.path.isfile(MODEL_PATH):

        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    # ========================================================
    # LOAD CT
    # ========================================================

    print()
    print("Loading CT...")

    nii = nib.load(
        CT_PATH
    )

    volume = nii.get_fdata(
        dtype=np.float32
    )

    print(
        "Volume shape:",
        volume.shape
    )

    print(
        "Original dtype:",
        volume.dtype
    )

    # ========================================================
    # NORMALIZE
    # ========================================================

    volume = normalize_ct(
        volume
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

    print()
    print("Loading trained model...")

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
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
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

    if isinstance(
        checkpoint,
        dict
    ):

        print(
            "Checkpoint epoch:",
            checkpoint.get(
                "epoch",
                "unknown"
            )
        )

        print(
            "Validation tumor Dice:",
            checkpoint.get(
                "tumor_dice",
                "unknown"
            )
        )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # INFERENCE
    # ========================================================

    # Expected NIfTI layout:
    # H x W x Z

    height = volume.shape[0]
    width = volume.shape[1]
    slices = volume.shape[2]

    final_prediction = np.zeros(
        (
            height,
            width,
            slices
        ),
        dtype=np.uint8
    )

    tumor_voxels = 0
    liver_voxels = 0

    print()
    print(
        f"Running inference on {slices} slices..."
    )

    for start in range(
        0,
        slices,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            slices
        )

        batch = []

        for z in range(
            start,
            end
        ):

            image = volume[
                :,
                :,
                z
            ]

            tensor = torch.from_numpy(
                image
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

            z = start + j

            prediction = predictions[
                j
            ]

            prediction = F.interpolate(
                prediction
                .unsqueeze(0)
                .unsqueeze(0)
                .float(),
                size=(
                    height,
                    width
                ),
                mode="nearest"
            )

            prediction = (
                prediction
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            final_prediction[
                :,
                :,
                z
            ] = prediction

        processed = end

        if (
            processed % 10 == 0
            or processed == slices
        ):

            print(
                f"  Slice "
                f"{processed}/{slices}"
            )

    # ========================================================
    # COUNT VOXELS
    # ========================================================

    liver_voxels = int(
        np.sum(
            final_prediction == 1
        )
    )

    tumor_voxels = int(
        np.sum(
            final_prediction == 2
        )
    )

    # ========================================================
    # CANCER DECISION
    # ========================================================

    cancer_detected = (
        tumor_voxels >= TUMOR_THRESHOLD
    )

    # ========================================================
    # SAVE MASK
    # ========================================================

    prediction_nii = nib.Nifti1Image(
        final_prediction,
        nii.affine,
        nii.header
    )

    nib.save(
        prediction_nii,
        PREDICTION_PATH
    )

    # ========================================================
    # FINAL RESULT
    # ========================================================

    print()
    print("=" * 70)
    print("CANCER PREDICTION RESULT")
    print("=" * 70)

    print()

    print(
        "Input:",
        CT_PATH
    )

    print()

    print(
        "Volume shape:",
        volume.shape
    )

    print()

    print(
        "Predicted liver voxels:",
        f"{liver_voxels:,}"
    )

    print(
        "Predicted tumor voxels:",
        f"{tumor_voxels:,}"
    )

    print(
        "Locked threshold:",
        f"{TUMOR_THRESHOLD:,}"
    )

    print()

    print(
        "FINAL DECISION:"
    )

    print()

    if cancer_detected:

        print(
            "🔴 CANCER DETECTED"
        )

    else:

        print(
            "🟢 NO CANCER DETECTED"
        )

    print()

    print(
        "Prediction mask saved:"
    )

    print(
        PREDICTION_PATH
    )

    print()

    print("=" * 70)
    print("PREDICTION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()