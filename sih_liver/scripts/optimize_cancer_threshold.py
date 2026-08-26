import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIG
# ============================================================

CSV_PATH = r"C:\lits_project\results\cancer_detection\cancer_detection_results.csv"

OUTPUT_DIR = r"C:\lits_project\results\cancer_detection"

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "threshold_analysis.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LiTS CANCER DETECTION THRESHOLD OPTIMIZATION")
print("=" * 70)

if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(
        f"Results file not found:\n{CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

print()
print("Cases loaded:", len(df))

required_columns = [
    "ground_truth_cancer",
    "predicted_tumor_voxels"
]

for column in required_columns:

    if column not in df.columns:

        raise RuntimeError(
            f"Required column missing: {column}"
        )


# ============================================================
# CLEAN DATA
# ============================================================

df = df.dropna(
    subset=required_columns
).copy()

df["ground_truth_cancer"] = (
    df["ground_truth_cancer"]
    .astype(int)
)

df["predicted_tumor_voxels"] = (
    df["predicted_tumor_voxels"]
    .astype(float)
)


# ============================================================
# SHOW DISTRIBUTION
# ============================================================

positive = df[
    df["ground_truth_cancer"] == 1
]["predicted_tumor_voxels"]

negative = df[
    df["ground_truth_cancer"] == 0
]["predicted_tumor_voxels"]


print()
print("=" * 70)
print("PREDICTED TUMOR VOLUME DISTRIBUTION")
print("=" * 70)

print()

print(
    f"Cancer cases     : {len(positive)}"
)

print(
    f"No-cancer cases  : {len(negative)}"
)

print()

print("Cancer cases:")

print(
    f"  Minimum : {positive.min():,.0f}"
)

print(
    f"  Median  : {positive.median():,.0f}"
)

print(
    f"  Maximum : {positive.max():,.0f}"
)

print()

print("No-cancer cases:")

print(
    f"  Minimum : {negative.min():,.0f}"
)

print(
    f"  Median  : {negative.median():,.0f}"
)

print(
    f"  Maximum : {negative.max():,.0f}"
)


# ============================================================
# THRESHOLDS
# ============================================================

unique_values = np.sort(
    df["predicted_tumor_voxels"]
    .unique()
)

# Test thresholds derived from actual predictions.
thresholds = set()

for value in unique_values:

    thresholds.add(
        max(0, float(value))
    )

    thresholds.add(
        max(0, float(value) + 1)
    )


# Also test useful round values.
for value in [

    0,
    1,
    5,
    10,
    25,
    50,
    75,
    100,
    150,
    200,
    300,
    500,
    750,
    1000,
    1500,
    2000,
    3000,
    5000,
    10000,
    20000,
    50000,
    100000

]:

    thresholds.add(
        float(value)
    )


thresholds = sorted(
    thresholds
)


# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true,
        dtype=np.int32
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int32
    )

    tp = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 1)
        )
    )

    tn = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 0)
        )
    )

    fp = int(
        np.sum(
            (y_true == 0)
            & (y_pred == 1)
        )
    )

    fn = int(
        np.sum(
            (y_true == 1)
            & (y_pred == 0)
        )
    )

    total = (
        tp + tn + fp + fn
    )

    accuracy = (
        (tp + tn) / total
        if total > 0
        else 0.0
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else 0.0
    )

    f1 = (
        2 * precision * sensitivity
        / (precision + sensitivity)
        if precision + sensitivity > 0
        else 0.0
    )

    balanced_accuracy = (
        sensitivity + specificity
    ) / 2.0

    return {

        "threshold": threshold,

        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,

        "accuracy": accuracy,

        "sensitivity": sensitivity,

        "specificity": specificity,

        "precision": precision,

        "f1": f1,

        "balanced_accuracy":
            balanced_accuracy
    }


# ============================================================
# RUN THRESHOLD SEARCH
# ============================================================

y_true = (
    df["ground_truth_cancer"]
    .values
)

tumor_volume = (
    df["predicted_tumor_voxels"]
    .values
)

all_results = []

for threshold in thresholds:

    y_pred = (
        tumor_volume >= threshold
    ).astype(int)

    result = calculate_metrics(
        y_true,
        y_pred
    )

    all_results.append(
        result
    )


results = pd.DataFrame(
    all_results
)


# ============================================================
# SAVE ALL RESULTS
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

results.to_csv(
    OUTPUT_CSV,
    index=False
)


# ============================================================
# BEST THRESHOLDS
# ============================================================

best_accuracy = results.loc[
    results["accuracy"].idxmax()
]

best_sensitivity = results.loc[
    results["sensitivity"].idxmax()
]

best_specificity = results.loc[
    results["specificity"].idxmax()
]

best_f1 = results.loc[
    results["f1"].idxmax()
]

best_balanced = results.loc[
    results["balanced_accuracy"].idxmax()
]


# ============================================================
# SENSITIVITY >= 90%
# ============================================================

high_sensitivity = results[
    results["sensitivity"] >= 0.90
].copy()

if len(high_sensitivity) > 0:

    best_high_sensitivity = (
        high_sensitivity
        .sort_values(
            [
                "specificity",
                "f1"
            ],
            ascending=False
        )
        .iloc[0]
    )

else:

    best_high_sensitivity = None


# ============================================================
# SENSITIVITY >= 95%
# ============================================================

very_high_sensitivity = results[
    results["sensitivity"] >= 0.95
].copy()

if len(very_high_sensitivity) > 0:

    best_95 = (
        very_high_sensitivity
        .sort_values(
            [
                "specificity",
                "f1"
            ],
            ascending=False
        )
        .iloc[0]
    )

else:

    best_95 = None


# ============================================================
# DISPLAY FUNCTION
# ============================================================

def print_result(
    title,
    row
):

    print()
    print(title)
    print("-" * 70)

    print(
        f"Threshold     : "
        f"{row['threshold']:,.0f}"
    )

    print(
        f"Accuracy      : "
        f"{row['accuracy']:.4f}"
    )

    print(
        f"Sensitivity   : "
        f"{row['sensitivity']:.4f}"
    )

    print(
        f"Specificity   : "
        f"{row['specificity']:.4f}"
    )

    print(
        f"Precision     : "
        f"{row['precision']:.4f}"
    )

    print(
        f"F1 Score      : "
        f"{row['f1']:.4f}"
    )

    print(
        f"Balanced Acc. : "
        f"{row['balanced_accuracy']:.4f}"
    )

    print()

    print(
        f"TP={int(row['tp'])}  "
        f"TN={int(row['tn'])}  "
        f"FP={int(row['fp'])}  "
        f"FN={int(row['fn'])}"
    )


# ============================================================
# DISPLAY RESULTS
# ============================================================

print()
print("=" * 70)
print("THRESHOLD OPTIMIZATION RESULTS")
print("=" * 70)

print_result(
    "BEST ACCURACY",
    best_accuracy
)

print_result(
    "BEST F1 SCORE",
    best_f1
)

print_result(
    "BEST BALANCED ACCURACY",
    best_balanced
)

print_result(
    "BEST SENSITIVITY",
    best_sensitivity
)

print_result(
    "BEST SPECIFICITY",
    best_specificity
)


if best_high_sensitivity is not None:

    print_result(
        "BEST THRESHOLD WITH SENSITIVITY >= 90%",
        best_high_sensitivity
    )

else:

    print()
    print(
        "No threshold achieved "
        "sensitivity >= 90%."
    )


if best_95 is not None:

    print_result(
        "BEST THRESHOLD WITH SENSITIVITY >= 95%",
        best_95
    )

else:

    print()
    print(
        "No threshold achieved "
        "sensitivity >= 95%."
    )


# ============================================================
# TOP 10 THRESHOLDS
# ============================================================

print()
print("=" * 70)
print("TOP 10 THRESHOLDS BY F1 SCORE")
print("=" * 70)

top10 = (
    results
    .sort_values(
        "f1",
        ascending=False
    )
    .head(10)
)

print()

print(
    f"{'Threshold':>12} "
    f"{'Accuracy':>10} "
    f"{'Sens.':>10} "
    f"{'Spec.':>10} "
    f"{'Precision':>10} "
    f"{'F1':>10}"
)

print("-" * 70)

for _, row in top10.iterrows():

    print(
        f"{row['threshold']:>12,.0f} "
        f"{row['accuracy']:>10.4f} "
        f"{row['sensitivity']:>10.4f} "
        f"{row['specificity']:>10.4f} "
        f"{row['precision']:>10.4f} "
        f"{row['f1']:>10.4f}"
    )


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("THRESHOLD ANALYSIS COMPLETE")
print("=" * 70)

print()

print(
    "Detailed results saved:"
)

print(
    OUTPUT_CSV
)

print()

print(
    "IMPORTANT:"
)

print(
    "These thresholds are being analyzed "
    "on the currently available cases."
)

print(
    "Do not treat the selected threshold "
    "as an unbiased final test result "
    "until it is validated on a separate "
    "validation set."
)