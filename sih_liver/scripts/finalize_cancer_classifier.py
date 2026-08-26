import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIG
# ============================================================

INPUT_CSV = r"C:\lits_project\results\cancer_detection\cancer_detection_results.csv"

OUTPUT_DIR = r"C:\lits_project\results\cancer_detection"

SPLIT_CSV = os.path.join(
    OUTPUT_DIR,
    "validation_test_split.csv"
)

THRESHOLD_CSV = os.path.join(
    OUTPUT_DIR,
    "validation_threshold_analysis.csv"
)

FINAL_CSV = os.path.join(
    OUTPUT_DIR,
    "final_test_cancer_results.csv"
)

# Fixed random seed for reproducibility
RANDOM_SEED = 42

# 70% validation / 30% test
VALIDATION_RATIO = 0.70


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("FINAL LiTS CANCER CLASSIFIER")
print("=" * 70)

if not os.path.isfile(INPUT_CSV):

    raise FileNotFoundError(
        f"Prediction CSV not found:\n{INPUT_CSV}"
    )

df = pd.read_csv(
    INPUT_CSV
)

required = [
    "case",
    "ground_truth_cancer",
    "predicted_tumor_voxels"
]

for column in required:

    if column not in df.columns:

        raise RuntimeError(
            f"Missing column: {column}"
        )

df = df.dropna(
    subset=required
).copy()

df["ground_truth_cancer"] = (
    df["ground_truth_cancer"]
    .astype(int)
)

df["predicted_tumor_voxels"] = (
    df["predicted_tumor_voxels"]
    .astype(float)
)

df = df.sort_values(
    "case"
).reset_index(
    drop=True
)


# ============================================================
# CHECK CLASS COUNTS
# ============================================================

positive = df[
    df["ground_truth_cancer"] == 1
]

negative = df[
    df["ground_truth_cancer"] == 0
]

print()

print(
    "Total cases:",
    len(df)
)

print(
    "Cancer cases:",
    len(positive)
)

print(
    "No-cancer cases:",
    len(negative)
)


# ============================================================
# STRATIFIED SPLIT
# ============================================================

rng = np.random.default_rng(
    RANDOM_SEED
)

validation_indices = []
test_indices = []

for label in [0, 1]:

    class_indices = np.where(
        df["ground_truth_cancer"].values
        == label
    )[0]

    class_indices = class_indices.copy()

    rng.shuffle(
        class_indices
    )

    n_validation = int(
        round(
            len(class_indices)
            * VALIDATION_RATIO
        )
    )

    # Ensure both sets receive cases
    n_validation = max(
        1,
        min(
            n_validation,
            len(class_indices) - 1
        )
    )

    validation_indices.extend(
        class_indices[
            :n_validation
        ]
    )

    test_indices.extend(
        class_indices[
            n_validation:
        ]
    )


validation_indices = sorted(
    validation_indices
)

test_indices = sorted(
    test_indices
)

validation = df.iloc[
    validation_indices
].copy()

test = df.iloc[
    test_indices
].copy()

validation["split"] = "validation"
test["split"] = "test"

combined = pd.concat(
    [
        validation,
        test
    ],
    ignore_index=True
)

combined = combined.sort_values(
    "case"
)

combined.to_csv(
    SPLIT_CSV,
    index=False
)


# ============================================================
# PRINT SPLIT
# ============================================================

print()

print("=" * 70)
print("CASE-LEVEL SPLIT")
print("=" * 70)

print()

print(
    "Validation cases:",
    len(validation)
)

print(
    "Test cases:",
    len(test)
)

print()

print(
    "Validation cancer:",
    int(
        validation[
            "ground_truth_cancer"
        ].sum()
    )
)

print(
    "Validation no-cancer:",
    int(
        (validation[
            "ground_truth_cancer"
        ] == 0).sum()
    )
)

print()

print(
    "Test cancer:",
    int(
        test[
            "ground_truth_cancer"
        ].sum()
    )
)

print(
    "Test no-cancer:",
    int(
        (test[
            "ground_truth_cancer"
        ] == 0).sum()
    )
)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    y_true = np.asarray(
        y_true
    ).astype(int)

    y_pred = np.asarray(
        y_pred
    ).astype(int)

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
# VALIDATION THRESHOLD SEARCH
# ============================================================

print()
print("=" * 70)
print("OPTIMIZING THRESHOLD ON VALIDATION SET")
print("=" * 70)

y_val = validation[
    "ground_truth_cancer"
].values

volume_val = validation[
    "predicted_tumor_voxels"
].values

# Candidate thresholds based ONLY on validation predictions
thresholds = sorted(
    set(
        [0, 1, 5, 10, 25, 50, 61, 64, 100,
         150, 200, 300, 500, 750, 1000,
         1500, 2000, 3000, 5000, 10000,
         20000, 50000, 100000]
        +
        list(
            volume_val
        )
    )
)

threshold_results = []

for threshold in thresholds:

    prediction = (
        volume_val >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        y_val,
        prediction
    )

    metrics[
        "threshold"
    ] = float(
        threshold
    )

    threshold_results.append(
        metrics
    )

threshold_df = pd.DataFrame(
    threshold_results
)

threshold_df = threshold_df[
    [
        "threshold",
        "tp",
        "tn",
        "fp",
        "fn",
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy"
    ]
]

threshold_df.to_csv(
    THRESHOLD_CSV,
    index=False
)


# ============================================================
# SELECT THRESHOLD
# ============================================================

# Prefer sensitivity >= 90%.
high_sensitivity = threshold_df[
    threshold_df["sensitivity"] >= 0.90
].copy()

if len(high_sensitivity) > 0:

    # Among thresholds with high sensitivity,
    # maximize specificity first, then F1.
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

    # Fallback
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


BEST_THRESHOLD = float(
    best["threshold"]
)


# ============================================================
# VALIDATION RESULT
# ============================================================

print()

print(
    "Selected threshold:",
    f"{BEST_THRESHOLD:,.0f}"
)

print()

print(
    "Validation performance:"
)

print(
    f"Accuracy      : "
    f"{best['accuracy']:.4f}"
)

print(
    f"Sensitivity   : "
    f"{best['sensitivity']:.4f}"
)

print(
    f"Specificity   : "
    f"{best['specificity']:.4f}"
)

print(
    f"Precision     : "
    f"{best['precision']:.4f}"
)

print(
    f"F1 Score      : "
    f"{best['f1']:.4f}"
)

print()

print(
    f"TP={int(best['tp'])} "
    f"TN={int(best['tn'])} "
    f"FP={int(best['fp'])} "
    f"FN={int(best['fn'])}"
)


# ============================================================
# LOCK THRESHOLD
# ============================================================

print()

print(
    "Threshold is now LOCKED."
)

print(
    "Evaluating untouched test set..."
)


# ============================================================
# FINAL TEST
# ============================================================

y_test = test[
    "ground_truth_cancer"
].values

volume_test = test[
    "predicted_tumor_voxels"
].values

test_prediction = (
    volume_test >= BEST_THRESHOLD
).astype(int)

test_metrics = calculate_metrics(
    y_test,
    test_prediction
)


# ============================================================
# ADD PREDICTIONS TO TEST DATA
# ============================================================

final_test = test.copy()

final_test[
    "predicted_cancer"
] = test_prediction

final_test[
    "prediction_text"
] = np.where(
    test_prediction == 1,
    "CANCER",
    "NO CANCER"
)

final_test[
    "correct"
] = (
    final_test[
        "ground_truth_cancer"
    ].values
    == test_prediction
)

final_test[
    "threshold_used"
] = BEST_THRESHOLD


final_test.to_csv(
    FINAL_CSV,
    index=False
)


# ============================================================
# FINAL RESULTS
# ============================================================

print()
print()
print("=" * 70)
print("FINAL LOCKED TEST RESULTS")
print("=" * 70)

print()

print(
    "Locked threshold:",
    f"{BEST_THRESHOLD:,.0f}",
    "tumor voxels"
)

print()

print(
    "Test cases:",
    len(test)
)

print()

print(
    "Confusion Matrix"
)

print(
    "----------------"
)

print(
    f"True Positive  : "
    f"{test_metrics['tp']}"
)

print(
    f"True Negative  : "
    f"{test_metrics['tn']}"
)

print(
    f"False Positive : "
    f"{test_metrics['fp']}"
)

print(
    f"False Negative : "
    f"{test_metrics['fn']}"
)

print()

print(
    "FINAL CANCER DETECTION METRICS"
)

print(
    "-------------------------------"
)

print(
    f"Accuracy       : "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Sensitivity    : "
    f"{test_metrics['sensitivity']:.4f}"
)

print(
    f"Specificity    : "
    f"{test_metrics['specificity']:.4f}"
)

print(
    f"Precision      : "
    f"{test_metrics['precision']:.4f}"
)

print(
    f"F1 Score       : "
    f"{test_metrics['f1']:.4f}"
)

print(
    f"Balanced Acc.  : "
    f"{test_metrics['balanced_accuracy']:.4f}"
)

print()

print(
    "Detailed final test results:"
)

print(
    FINAL_CSV
)

print()

print(
    "Validation threshold analysis:"
)

print(
    THRESHOLD_CSV
)

print()

print(
    "Case split:"
)

print(
    SPLIT_CSV
)

print()

print("=" * 70)
print("FINAL CANCER CLASSIFIER COMPLETE")
print("=" * 70)