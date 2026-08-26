import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIG
# ============================================================

INPUT_CSV = r"C:\lits_project\results\cancer_detection\cancer_detection_results.csv"

SPLIT_CSV = r"C:\lits_project\results\cancer_detection\validation_test_split.csv"

OUTPUT_DIR = r"C:\lits_project\results\cancer_detection"

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "final_51_case_cancer_report.csv"
)

# IMPORTANT:
# Use the locked threshold selected previously.
# The finalization script should have selected this value.
# We read it from the validation analysis instead of
# hard-coding it.

THRESHOLD_ANALYSIS = os.path.join(
    OUTPUT_DIR,
    "validation_threshold_analysis.csv"
)


# ============================================================
# LOAD ORIGINAL PREDICTIONS
# ============================================================

print("=" * 70)
print("FINAL 51-CASE CANCER DETECTION REPORT")
print("=" * 70)

if not os.path.isfile(INPUT_CSV):
    raise FileNotFoundError(
        f"Missing:\n{INPUT_CSV}"
    )

if not os.path.isfile(THRESHOLD_ANALYSIS):
    raise FileNotFoundError(
        f"Missing:\n{THRESHOLD_ANALYSIS}"
    )

df = pd.read_csv(INPUT_CSV)

threshold_df = pd.read_csv(
    THRESHOLD_ANALYSIS
)


# ============================================================
# GET LOCKED THRESHOLD
# ============================================================

# We need to reproduce the same selection rule:
# sensitivity >= 90%, then maximize specificity,
# F1, and accuracy.

high_sensitivity = threshold_df[
    threshold_df["sensitivity"] >= 0.90
].copy()

if len(high_sensitivity) > 0:

    best = (
        high_sensitivity
        .sort_values(
            [
                "specificity",
                "f1",
                "accuracy"
            ],
            ascending=False
        )
        .iloc[0]
    )

else:

    best = (
        threshold_df
        .sort_values(
            [
                "f1",
                "balanced_accuracy"
            ],
            ascending=False
        )
        .iloc[0]
    )


LOCKED_THRESHOLD = float(
    best["threshold"]
)


# ============================================================
# CALCULATE FINAL PREDICTIONS
# ============================================================

df["ground_truth_cancer"] = (
    df["ground_truth_cancer"]
    .astype(int)
)

df["predicted_tumor_voxels"] = (
    df["predicted_tumor_voxels"]
    .astype(float)
)

df["locked_threshold"] = (
    LOCKED_THRESHOLD
)

df["predicted_cancer"] = (
    df["predicted_tumor_voxels"]
    >= LOCKED_THRESHOLD
).astype(int)

df["ground_truth_label"] = np.where(
    df["ground_truth_cancer"] == 1,
    "CANCER",
    "NO CANCER"
)

df["predicted_label"] = np.where(
    df["predicted_cancer"] == 1,
    "CANCER",
    "NO CANCER"
)

df["result"] = np.where(
    df["ground_truth_cancer"]
    == df["predicted_cancer"],
    "CORRECT",
    "WRONG"
)


# ============================================================
# SORT CASES
# ============================================================

df = df.sort_values(
    "case"
).reset_index(
    drop=True
)


# ============================================================
# SAVE REPORT
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

actual = df[
    "ground_truth_cancer"
].values

predicted = df[
    "predicted_cancer"
].values

tp = int(
    np.sum(
        (actual == 1)
        & (predicted == 1)
    )
)

tn = int(
    np.sum(
        (actual == 0)
        & (predicted == 0)
    )
)

fp = int(
    np.sum(
        (actual == 0)
        & (predicted == 1)
    )
)

fn = int(
    np.sum(
        (actual == 1)
        & (predicted == 0)
    )
)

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


# ============================================================
# PRINT CASE-BY-CASE RESULTS
# ============================================================

print()

print(
    f"LOCKED THRESHOLD: "
    f"{LOCKED_THRESHOLD:,.0f} tumor voxels"
)

print()

print(
    "CASE-BY-CASE RESULTS"
)

print("-" * 70)

print(
    f"{'Case':<12}"
    f"{'Actual':<15}"
    f"{'Predicted':<15}"
    f"{'Tumor Voxels':>15}"
    f"  Result"
)

print("-" * 70)

for _, row in df.iterrows():

    print(
        f"{str(row['case']):<12}"
        f"{row['ground_truth_label']:<15}"
        f"{row['predicted_label']:<15}"
        f"{row['predicted_tumor_voxels']:>15,.0f}"
        f"  {row['result']}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("FINAL 51-CASE SUMMARY")
print("=" * 70)

print()

print(
    f"Total cases      : {total}"
)

print(
    f"Cancer cases     : {int(actual.sum())}"
)

print(
    f"No-cancer cases  : {int((actual == 0).sum())}"
)

print()

print(
    "Confusion Matrix"
)

print(
    "----------------"
)

print(
    f"True Positive    : {tp}"
)

print(
    f"True Negative    : {tn}"
)

print(
    f"False Positive   : {fp}"
)

print(
    f"False Negative   : {fn}"
)

print()

print(
    "51-CASE METRICS"
)

print(
    "---------------"
)

print(
    f"Accuracy         : {accuracy:.4f}"
)

print(
    f"Sensitivity      : {sensitivity:.4f}"
)

print(
    f"Specificity      : {specificity:.4f}"
)

print(
    f"Precision        : {precision:.4f}"
)

print(
    f"F1 Score         : {f1:.4f}"
)

print()

print(
    "Report saved:"
)

print(
    OUTPUT_CSV
)

print()

print("=" * 70)
print("REPORT COMPLETE")
print("=" * 70)