import os
import nibabel as nib
import numpy as np

ROOT = r"G:\My Drive\lits_finetuned\nnUNet_raw\Dataset601_LiTS"

images = os.path.join(ROOT, "imagesTr")
labels = os.path.join(ROOT, "labelsTr")

print("=" * 70)
print("LiTS IMAGE / LABEL METADATA CHECK")
print("=" * 70)

problems = []

for i in range(51):

    case = f"case_{i:04d}"

    image_path = os.path.join(
        images,
        f"{case}_0000.nii"
    )

    label_path = os.path.join(
        labels,
        f"{case}.nii"
    )

    image = nib.load(image_path)
    label = nib.load(label_path)

    image_shape = image.shape
    label_shape = label.shape

    image_spacing = np.asarray(
        image.header.get_zooms()[:3]
    )

    label_spacing = np.asarray(
        label.header.get_zooms()[:3]
    )

    image_affine = image.affine
    label_affine = label.affine

    shape_ok = image_shape == label_shape
    affine_ok = np.allclose(
        image_affine,
        label_affine,
        atol=1e-3
    )

    if not shape_ok or not affine_ok:

        problems.append(case)

        print()
        print(f"{case} -> PROBLEM")

        print("  Image shape   :", image_shape)
        print("  Label shape   :", label_shape)

        print("  Image spacing :", image_spacing)
        print("  Label spacing :", label_spacing)

        print("  Image affine:")
        print(image_affine)

        print("  Label affine:")
        print(label_affine)

    else:

        print(
            f"{case} -> OK | "
            f"shape={image_shape}"
        )

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print("Total cases :", 51)
print("Problems    :", len(problems))

if problems:
    print("Problem cases:")
    for case in problems:
        print(" -", case)
else:
    print("All image/label metadata matches.")