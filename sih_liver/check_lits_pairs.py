import os
import nibabel as nib
import numpy as np

ROOT = r"G:\My Drive\lits_finetuned"

# Find all CT volumes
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
            index = int(name.replace("volume-", "").replace(".nii", ""))
            volumes.append((index, os.path.join(folder_path, name)))

volumes.sort()

# Find all segmentation masks
seg_dir = os.path.join(ROOT, "segmentations")

segmentations = {}

for name in os.listdir(seg_dir):
    if name.startswith("segmentation-") and name.endswith(".nii"):
        index = int(
            name.replace("segmentation-", "").replace(".nii", "")
        )
        segmentations[index] = os.path.join(seg_dir, name)


print("=" * 70)
print("LiTS DATASET PAIR VERIFICATION")
print("=" * 70)

print(f"CT volumes found       : {len(volumes)}")
print(f"Segmentation masks     : {len(segmentations)}")
print()

valid = 0
missing = 0
mismatch = 0

for index, volume_path in volumes:

    if index not in segmentations:
        print(f"[{index}] MISSING SEGMENTATION")
        missing += 1
        continue

    mask_path = segmentations[index]

    volume = nib.load(volume_path)
    mask = nib.load(mask_path)

    volume_shape = volume.shape
    mask_shape = mask.shape

    volume_spacing = volume.header.get_zooms()[:3]
    mask_spacing = mask.header.get_zooms()[:3]

    labels = np.unique(np.asarray(mask.dataobj))

    if volume_shape != mask_shape:
        print(
            f"[{index}] SHAPE MISMATCH | "
            f"Volume={volume_shape} | Mask={mask_shape}"
        )
        mismatch += 1
        continue

    print(
        f"[{index:02d}] OK | "
        f"Shape={volume_shape} | "
        f"Spacing={volume_spacing} | "
        f"Labels={labels.tolist()}"
    )

    valid += 1


print()
print("=" * 70)
print("VERIFICATION SUMMARY")
print("=" * 70)

print(f"Valid pairs           : {valid}")
print(f"Missing masks         : {missing}")
print(f"Shape mismatches      : {mismatch}")
print(f"Total CT volumes      : {len(volumes)}")
print("=" * 70)

if valid == len(volumes) and missing == 0 and mismatch == 0:
    print("STATUS: ALL CT/MASK PAIRS ARE VALID")
else:
    print("STATUS: DATASET NEEDS FURTHER INSPECTION")