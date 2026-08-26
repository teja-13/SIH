import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import LIVER_MODEL_PATH, VISUALIZATIONS_DIR, model_artifact_available

MODEL_SIZE = 256
BATCH_SIZE = 32
TUMOR_THRESHOLD = 61
_model = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DoubleConv(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor):
        return self.block(tensor)


class Down(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(input_channels, output_channels))

    def forward(self, tensor):
        return self.block(tensor)


class Up(nn.Module):
    def __init__(self, input_channels, skip_channels, output_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(input_channels, output_channels, 2, stride=2)
        self.conv = DoubleConv(output_channels + skip_channels, output_channels)

    def forward(self, tensor, skip):
        tensor = self.up(tensor)
        height_delta = skip.size(2) - tensor.size(2)
        width_delta = skip.size(3) - tensor.size(3)
        if height_delta or width_delta:
            tensor = F.pad(tensor, [width_delta // 2, width_delta - width_delta // 2,
                                     height_delta // 2, height_delta - height_delta // 2])
        return self.conv(torch.cat([skip, tensor], dim=1))


class LiverUNet(nn.Module):
    def __init__(self, base_channels=16, classes=3):
        super().__init__()
        channel_1 = base_channels
        channel_2 = base_channels * 2
        channel_3 = base_channels * 4
        channel_4 = base_channels * 8
        channel_5 = base_channels * 16
        self.e1 = DoubleConv(1, channel_1)
        self.e2 = Down(channel_1, channel_2)
        self.e3 = Down(channel_2, channel_3)
        self.e4 = Down(channel_3, channel_4)
        self.b = Down(channel_4, channel_5)
        self.d4 = Up(channel_5, channel_4, channel_4)
        self.d3 = Up(channel_4, channel_3, channel_3)
        self.d2 = Up(channel_3, channel_2, channel_2)
        self.d1 = Up(channel_2, channel_1, channel_1)
        self.out = nn.Conv2d(channel_1, classes, 1)

    def forward(self, tensor):
        encoder_1 = self.e1(tensor)
        encoder_2 = self.e2(encoder_1)
        encoder_3 = self.e3(encoder_2)
        encoder_4 = self.e4(encoder_3)
        bottleneck = self.b(encoder_4)
        decoder_4 = self.d4(bottleneck, encoder_4)
        decoder_3 = self.d3(decoder_4, encoder_3)
        decoder_2 = self.d2(decoder_3, encoder_2)
        decoder_1 = self.d1(decoder_2, encoder_1)
        return self.out(decoder_1)


def is_available():
    return model_artifact_available(LIVER_MODEL_PATH)


def load_liver_model():
    global _model
    if _model is not None:
        return True
    if not is_available():
        raise FileNotFoundError(f"Liver model file not found at: {LIVER_MODEL_PATH}")
    checkpoint = torch.load(LIVER_MODEL_PATH, map_location=_device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model = LiverUNet().to(_device)
    model.load_state_dict(state_dict)
    model.eval()
    _model = model
    return True


def _normalize_ct(volume):
    return ((np.clip(volume.astype(np.float32), -200, 250) + 200.0) / 450.0).astype(np.float32)


def _predict_volume(volume):
    normalized = _normalize_ct(volume)
    predicted_volume = np.zeros(normalized.shape, dtype=np.uint8)
    for start in range(0, normalized.shape[2], BATCH_SIZE):
        end = min(start + BATCH_SIZE, normalized.shape[2])
        slices = [
            F.interpolate(torch.from_numpy(normalized[:, :, index]).unsqueeze(0).unsqueeze(0),
                          size=(MODEL_SIZE, MODEL_SIZE), mode="bilinear", align_corners=False).squeeze(0)
            for index in range(start, end)
        ]
        batch = torch.stack(slices).to(_device)
        with torch.inference_mode():
            predictions = torch.argmax(_model(batch), dim=1).cpu().numpy()
        for offset, prediction in enumerate(predictions):
            restored = F.interpolate(torch.from_numpy(prediction).float().unsqueeze(0).unsqueeze(0),
                                     size=normalized.shape[:2], mode="nearest").squeeze().numpy()
            predicted_volume[:, :, start + offset] = restored.astype(np.uint8)
    return predicted_volume


def _save_visualization(normalized, prediction, label):
    middle_slice = normalized.shape[2] // 2
    image = normalized[:, :, middle_slice]
    mask = prediction[:, :, middle_slice]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("CT slice")
    axes[1].imshow(mask, cmap="viridis", vmin=0, vmax=2)
    axes[1].set_title("Liver U-Net mask")
    overlay = np.stack([image, image, image], axis=-1)
    overlay[mask == 1] = [0.1, 0.8, 0.2]
    overlay[mask == 2] = [0.95, 0.1, 0.1]
    axes[2].imshow(overlay)
    axes[2].set_title(label)
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    filename = f"liver_seg_{uuid.uuid4().hex[:8]}.png"
    figure.savefig(VISUALIZATIONS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return f"/static/visualizations/{filename}"


def predict_liver(image_path):
    load_liver_model()
    scan = nib.load(image_path)
    volume = np.asarray(scan.dataobj)
    if volume.ndim != 3:
        raise ValueError("Liver analysis requires a 3D NIfTI scan (.nii or .nii.gz).")
    prediction = _predict_volume(volume)
    tumor_voxels = int(np.count_nonzero(prediction == 2))
    liver_voxels = int(np.count_nonzero(prediction == 1))
    cancer_detected = tumor_voxels >= TUMOR_THRESHOLD
    label = "MALIGNANT" if cancer_detected else "NON-MALIGNANT"
    confidence = min(0.99, max(0.5, tumor_voxels / (TUMOR_THRESHOLD * 2)))
    visualization_url = _save_visualization(_normalize_ct(volume), prediction, f"Liver result: {label}")
    return {
        "success": True,
        "cancer_type": "liver",
        "prediction": label,
        "confidence": float(confidence),
        "model_used": "LiTS 2D U-Net Tumor Segmentation",
        "visualization_url": visualization_url,
        "details": {
            "dataset": "LiTS (Liver Tumor Segmentation)",
            "class_probabilities": {"NON-MALIGNANT": 1.0 - confidence, "MALIGNANT": confidence},
            "segmentation_classes": {"0": "background", "1": "liver", "2": "tumor"},
            "tumor_voxels": tumor_voxels,
            "liver_voxels": liver_voxels,
            "decision_threshold": TUMOR_THRESHOLD,
            "volume_shape": list(volume.shape),
        },
    }