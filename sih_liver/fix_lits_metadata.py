import os
import shutil
import nibabel as nib
import numpy as np

ROOT = r"G:\My Drive\lits_finetuned\nnUNet_raw\Dataset601_LiTS"

IMAGES = os.path.join(ROOT, "imagesTr")
LABELS = os.path.join(ROOT, "labelsTr")

PROBLEM_CASES = [48, 49, 50]

print("=" * 70)
print("REPAIRING LiTS SEGMENTATION METADATA")
print("=" * 70)

for case_id in PROBLEM_CASES:

    case = f"case_{case_id:04d}"

    image_path = os.path.join(
        IMAGES,
        f"{case}_0000.nii"
    )

    label_path = os.path.join(
        LABELS,
        f"{case}.nii"
    )

    backup_path = label_path + ".backup"

    print()
    print(f"Processing {case}...")

    # Load CT and segmentation
    image = nib.load(image_path)
    label = nib.load(label_path)

    print("  Image shape :", image.shape)
    print("  Label shape :", label.shape)

    if image.shape != label.shape:
        raise RuntimeError(
            f"{case}: shape mismatch. "
            f"Image={image.shape}, Label={label.shape}"
        )

    # Preserve original label file
    if not os.path.exists(backup_path):
        shutil.copy2(label_path, backup_path)
        print("  Backup created.")

    # Load segmentation voxel data
    label_data = np.asanyarray(label.dataobj)

    # Verify labels before modification
    unique_before = np.unique(label_data)

    print(
        "  Labels before:",
        unique_before.tolist()
    )

    # Create new NIfTI using:
    #   - EXACT original segmentation voxel data
    #   - CT affine
    #   - CT header geometry
    repaired = nib.Nifti1Image(
        label_data,
        image.affine,
        header=image.header.copy()
    )

    # Make sure datatype remains appropriate for segmentation
    repaired.set_data_dtype(label_data.dtype)

    # Save repaired segmentation
    nib.save(
        repaired,
        label_path
    )

    # Reload and verify
    check = nib.load(label_path)

    unique_after = np.unique(
        np.asanyarray(check.dataobj)
    )

    print(
        "  Labels after :",
        unique_after.tolist()
    )

    print(
        "  Image spacing:",
        image.header.get_zooms()[:3]
    )

    print(
        "  Label spacing:",
        check.header.get_zooms()[:3]
    )

    print(f"  {case} repaired successfully.")

print()
print("=" * 70)
print("REPAIR COMPLETE")
print("=" * 70)
print()
print("Backups:")
for case_id in PROBLEM_CASES:
    print(
        f"case_{case_id:04d}.nii.backup"
    )