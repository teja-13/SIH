import numpy as np
import nibabel as nib


PREDICTION = r"C:\lits_project\results\cancer_detection\volume-31_tumor_prediction.nii.gz"

GROUND_TRUTH = r"D:\My Drive\lits_finetuned\segmentations\segmentation-31.nii"


def dice(pred, gt):

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    denominator = (
        pred.sum()
        + gt.sum()
    )

    if denominator == 0:
        return 1.0

    return (
        2.0 * intersection
        / denominator
    )


def iou(pred, gt):

    intersection = np.logical_and(
        pred,
        gt
    ).sum()

    union = np.logical_or(
        pred,
        gt
    ).sum()

    if union == 0:
        return 1.0

    return intersection / union


def precision_recall(pred, gt):

    tp = np.logical_and(
        pred,
        gt
    ).sum()

    fp = np.logical_and(
        pred,
        ~gt
    ).sum()

    fn = np.logical_and(
        ~pred,
        gt
    ).sum()

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    return precision, recall


print("=" * 70)
print("CASE 31 VERIFICATION")
print("=" * 70)

print()
print("Prediction:")
print(PREDICTION)

print()
print("Ground truth:")
print(GROUND_TRUTH)


# ------------------------------------------------------------
# Load
# ------------------------------------------------------------

pred = nib.load(
    PREDICTION
).get_fdata()

gt = nib.load(
    GROUND_TRUTH
).get_fdata()


print()
print("Prediction shape:", pred.shape)
print("Ground truth shape:", gt.shape)


if pred.shape != gt.shape:

    raise RuntimeError(
        f"Shape mismatch: "
        f"{pred.shape} vs {gt.shape}"
    )


# ------------------------------------------------------------
# Masks
# ------------------------------------------------------------

pred_liver = (
    pred == 1
)

gt_liver = (
    gt == 1
)

pred_tumor = (
    pred == 2
)

gt_tumor = (
    gt == 2
)


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

liver_dice = dice(
    pred_liver,
    gt_liver
)

tumor_dice = dice(
    pred_tumor,
    gt_tumor
)

tumor_iou = iou(
    pred_tumor,
    gt_tumor
)

tumor_precision, tumor_recall = (
    precision_recall(
        pred_tumor,
        gt_tumor
    )
)


# ------------------------------------------------------------
# Counts
# ------------------------------------------------------------

gt_tumor_voxels = int(
    gt_tumor.sum()
)

pred_tumor_voxels = int(
    pred_tumor.sum()
)

gt_liver_voxels = int(
    gt_liver.sum()
)

pred_liver_voxels = int(
    pred_liver.sum()
)


# ------------------------------------------------------------
# Cancer decision
# ------------------------------------------------------------

cancer_detected = (
    pred_tumor_voxels >= 61
)

actual_cancer = (
    gt_tumor_voxels > 0
)


# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print()
print("=" * 70)
print("CASE 31 RESULTS")
print("=" * 70)

print()

print(
    "Actual cancer:",
    "YES" if actual_cancer else "NO"
)

print(
    "Model prediction:",
    "CANCER DETECTED"
    if cancer_detected
    else "NO CANCER"
)

print()

print(
    "Ground-truth tumor voxels:",
    f"{gt_tumor_voxels:,}"
)

print(
    "Predicted tumor voxels:",
    f"{pred_tumor_voxels:,}"
)

print()

print(
    "Ground-truth liver voxels:",
    f"{gt_liver_voxels:,}"
)

print(
    "Predicted liver voxels:",
    f"{pred_liver_voxels:,}"
)

print()

print("Segmentation metrics")
print("--------------------")

print(
    f"Liver Dice      : {liver_dice:.4f}"
)

print(
    f"Tumor Dice      : {tumor_dice:.4f}"
)

print(
    f"Tumor IoU       : {tumor_iou:.4f}"
)

print(
    f"Tumor Precision : {tumor_precision:.4f}"
)

print(
    f"Tumor Recall    : {tumor_recall:.4f}"
)

print()

print("=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)