# compute_class_weight.py
from typing import List
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


SUPPORTED_EXTENSIONS = {
    ".tif",
    ".tiff",
    ".npy",
}


def read_mask(path: Path) -> np.ndarray:
    """Read one binary 2D/3D mask from disk."""

    suffix = path.suffix.lower()

    if suffix in {".tif", ".tiff"}:
        mask = tifffile.imread(path)

    elif suffix == ".npy":
        mask = np.load(path, mmap_mode="r")

    else:
        raise ValueError(f"Unsupported mask format: {path}")

    return np.asarray(mask)


def find_mask_files(mask_dir: Path) -> List[Path]:
    """Find supported mask files recursively."""

    files = [
        path
        for path in mask_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    return sorted(files)


def compute_pos_weight(
    mask_dir: Path,
    threshold: float = 0.5,
) -> dict:
    """
    Compute BCEWithLogitsLoss pos_weight.

    Pixels/voxels with values greater than `threshold`
    are considered nuclei.
    """

    mask_files = find_mask_files(mask_dir)

    if not mask_files:
        raise RuntimeError(
            f"No TIFF or NumPy masks found in {mask_dir}"
        )

    total_positive = 0
    total_negative = 0
    valid_files = 0

    print(f"Found {len(mask_files)} mask files.")

    for index, path in enumerate(mask_files, start=1):
        try:
            mask = read_mask(path)

            if mask.size == 0:
                print(f"[SKIP EMPTY] {path}")
                continue

            # Works for masks encoded as:
            # 0/1, 0/255, 0/65535, etc.
            positive = np.count_nonzero(mask > threshold)
            negative = mask.size - positive

            total_positive += int(positive)
            total_negative += int(negative)
            valid_files += 1

            positive_fraction = positive / mask.size

            print(
                f"[{index:4d}/{len(mask_files):4d}] "
                f"{path.name} | "
                f"shape={mask.shape} | "
                f"positive={positive:,} | "
                f"foreground={100 * positive_fraction:.4f}%"
            )

        except Exception as error:
            print(f"[SKIP ERROR] {path}: {error}")

    if valid_files == 0:
        raise RuntimeError("No valid mask files were read.")

    if total_positive == 0:
        raise RuntimeError(
            "No positive nuclei pixels were found. "
            "Check the mask values and threshold."
        )

    total_pixels = total_positive + total_negative
    positive_fraction = total_positive / total_pixels
    negative_fraction = total_negative / total_pixels

    pos_weight = total_negative / total_positive

    return {
        "mask_directory": str(mask_dir),
        "number_of_files": valid_files,
        "total_pixels": total_pixels,
        "positive_pixels": total_positive,
        "negative_pixels": total_negative,
        "positive_fraction": positive_fraction,
        "negative_fraction": negative_fraction,
        "pos_weight": pos_weight,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute the positive class weight for binary "
            "nuclei segmentation masks."
        )
    )

    parser.add_argument(
        "--mask_dir",
        type=Path,
        default=Path(
            "/bil/users/psimko/connects/segmentation/data/masks/"
        ),
        help="Directory containing the segmentation masks.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help=(
            "Mask values greater than this threshold are "
            "considered foreground."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for saving the results as JSON.",
    )

    args = parser.parse_args()

    mask_dir = args.mask_dir.expanduser().resolve()

    if not mask_dir.exists():
        raise FileNotFoundError(
            f"Mask directory does not exist: {mask_dir}"
        )

    results = compute_pos_weight(
        mask_dir=mask_dir,
        threshold=args.threshold,
    )

    print("\n" + "=" * 60)
    print("Class-weight results")
    print("=" * 60)
    print(f"Valid mask files:     {results['number_of_files']:,}")
    print(f"Total pixels/voxels:  {results['total_pixels']:,}")
    print(f"Nuclei pixels:        {results['positive_pixels']:,}")
    print(f"Background pixels:    {results['negative_pixels']:,}")
    print(
        f"Nuclei fraction:      "
        f"{100 * results['positive_fraction']:.6f}%"
    )
    print(
        f"Background fraction:  "
        f"{100 * results['negative_fraction']:.6f}%"
    )
    print(f"Recommended pos_weight: {results['pos_weight']:.6f}")
    print("=" * 60)

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(args.output, "w") as file:
            json.dump(results, file, indent=4)

        print(f"Saved results to: {args.output}")


if __name__ == "__main__":
    main()