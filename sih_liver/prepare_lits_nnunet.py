import os
import shutil

ROOT = r"G:\My Drive\lits_finetuned"

RAW = os.path.join(ROOT, "nnUNet_raw")
DATASET = os.path.join(RAW, "Dataset601_LiTS")

IMAGES = os.path.join(DATASET, "imagesTr")
LABELS = os.path.join(DATASET, "labelsTr")

os.makedirs(IMAGES, exist_ok=True)
os.makedirs(LABELS, exist_ok=True)

# Locate all CT volumes
volumes = []

for folder in [
    "volume_pt1",
    "volume_pt2",
    "volume_pt3",
    "volume_pt4",
    "volume_pt5",
]:
    folder_path = os.path.join(ROOT, folder)

    for name in os.listdir(folder_path):
        if name.startswith("volume-") and name.endswith(".nii"):
            index = int(
                name.replace("volume-", "").replace(".nii", "")
            )

            volumes.append(
                (index, os.path.join(folder_path, name))
            )

volumes.sort()

print("=" * 70)
print("PREPARING LiTS FOR nnU-Net v2")
print("=" * 70)

print(f"Found CT volumes: {len(volumes)}")

for case_id, volume_path in volumes:

    segmentation_path = os.path.join(
        ROOT,
        "segmentations",
        f"segmentation-{case_id}.nii"
    )

    if not os.path.exists(segmentation_path):
        raise FileNotFoundError(
            f"Missing segmentation for case {case_id}"
        )

    case_name = f"case_{case_id:04d}"

    image_destination = os.path.join(
        IMAGES,
        f"{case_name}_0000.nii"
    )

    label_destination = os.path.join(
        LABELS,
        f"{case_name}.nii"
    )

    shutil.copy2(
        volume_path,
        image_destination
    )

    shutil.copy2(
        segmentation_path,
        label_destination
    )

    print(
        f"[{case_id:02d}] "
        f"{case_name} prepared"
    )

print()
print("=" * 70)
print("DATASET PREPARATION COMPLETE")
print("=" * 70)

print(f"Images : {len(os.listdir(IMAGES))}")
print(f"Labels : {len(os.listdir(LABELS))}")

print()
print("Dataset:")
print(DATASET)