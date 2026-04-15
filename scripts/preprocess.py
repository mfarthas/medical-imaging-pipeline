"""Step 2 — Preprocess cardiac CT slices.

Pipeline per slice (applied in order):
  1. HU windowing  — cardiac window (center=400, width=1500), normalised to [0,1]
  2. Resampling    — SimpleITK resample to 256x256 pixels
  3. Z-score norm  — subtract mean, divide by std
  4. Segmentation  — threshold >0.6 to binary mask; zero-out background

Saves preprocessed arrays and masks to data/processed/preprocessed/.
Writes a label CSV alongside so train_classifier.py can read ground-truth labels.

Usage:
    python scripts/preprocess.py
    python scripts/preprocess.py --metadata data/processed/metadata.csv \
        --out-dir data/processed/preprocessed
"""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk

from utils import hu_window, zscore_normalise, segmentation_mask

import matplotlib  # noqa: E402
matplotlib.use("Agg")  # must precede pyplot import
import matplotlib.pyplot as plt  # noqa: E402

LOGGER = logging.getLogger(__name__)

CARDIAC_CENTER = 400.0
CARDIAC_WIDTH = 1500.0
TARGET_SIZE = 256


def resample_to_size(array: np.ndarray, target: int = TARGET_SIZE) -> np.ndarray:
    """Resample a 2-D array to (target x target) using SimpleITK.

    Args:
        array: Input 2-D float array.
        target: Output spatial dimension (same for both axes).

    Returns:
        Resampled float32 array of shape (target, target).
    """
    img = sitk.GetImageFromArray(array.astype(np.float32))
    orig_size = img.GetSize()           # (width, height) in SimpleITK convention
    orig_spacing = img.GetSpacing()     # (sx, sy)

    new_spacing = [
        orig_spacing[0] * orig_size[0] / target,
        orig_spacing[1] * orig_size[1] / target,
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize((target, target))
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(float(array.min()))

    resampled = resampler.Execute(img)
    return sitk.GetArrayFromImage(resampled).astype(np.float32)


def preprocess_slice(
    hu_array: np.ndarray,
    window_center: float = CARDIAC_CENTER,
    window_width: float = CARDIAC_WIDTH,
    target_size: int = TARGET_SIZE,
    mask_threshold: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the full preprocessing pipeline on one HU slice.

    Steps: window → resample → z-score normalise → segment → mask.

    Args:
        hu_array: Raw 2-D float32 HU array from parse_dicoms.
        window_center: HU window centre (default cardiac: 400).
        window_width: HU window width (default: 1500).
        target_size: Output pixel dimension after resampling.
        mask_threshold: Z-score threshold for binary mask.

    Returns:
        Tuple of (windowed, resampled, normalised, masked):
          - windowed:   [0,1]-scaled float32 at original resolution
          - resampled:  [0,1]-scaled float32 at target_size x target_size
          - normalised: z-score normalised float32
          - masked:     z-score array with background zeroed
    """
    # 1. HU windowing
    windowed = hu_window(hu_array, center=window_center, width=window_width)

    # 2. Resample to target size
    resampled = resample_to_size(windowed, target=target_size)

    # 3. Z-score normalise
    normalised = zscore_normalise(resampled)

    # 4. Segmentation mask + apply
    mask = segmentation_mask(normalised, threshold=mask_threshold)
    masked = normalised * mask.astype(np.float32)

    return windowed, resampled, normalised, masked


def visualize_preprocessing(
    hu_array: np.ndarray,
    out_path: Path,
    title: str = "Preprocessing pipeline",
    window_center: float = CARDIAC_CENTER,
    window_width: float = CARDIAC_WIDTH,
) -> None:
    """Plot four preprocessing stages side-by-side and save to disk.

    Subplots: raw HU | windowed | normalised | masked.

    Args:
        hu_array: Raw 2-D HU array.
        out_path: File path to save the figure (PNG).
        title: Figure suptitle.
        window_center: HU window centre.
        window_width: HU window width.
    """
    windowed, resampled, normalised, masked = preprocess_slice(
        hu_array,
        window_center=window_center,
        window_width=window_width,
    )

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(title, fontsize=13)

    axes[0].imshow(hu_array, cmap="gray")
    axes[0].set_title("Raw HU")
    axes[0].axis("off")

    axes[1].imshow(windowed, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(f"Windowed\n(C={window_center}, W={window_width})")
    axes[1].axis("off")

    axes[2].imshow(normalised, cmap="gray")
    axes[2].set_title("Z-score normalised\n(256×256)")
    axes[2].axis("off")

    axes[3].imshow(masked, cmap="gray")
    axes[3].set_title("Masked\n(threshold>0.6)")
    axes[3].axis("off")

    plt.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved preprocessing visualisation to '%s'.", out_path)


def preprocess_dataset(
    metadata_csv: Path,
    out_dir: Path,
    figures_dir: Path,
    window_center: float = CARDIAC_CENTER,
    window_width: float = CARDIAC_WIDTH,
    n_vis: int = 2,
) -> pd.DataFrame:
    """Preprocess all slices listed in metadata_csv.

    Reads each HU array, runs the pipeline, saves preprocessed arrays and
    binary masks, and writes a labels CSV for the classifier step.

    Args:
        metadata_csv: Path to data/processed/metadata.csv from parse_dicoms.
        out_dir: Directory for preprocessed arrays and masks.
        figures_dir: Directory for preprocessing visualisations.
        window_center: HU window centre.
        window_width: HU window width.
        n_vis: How many example visualisations to save.

    Returns:
        DataFrame mapping each slice to its preprocessed paths and label.
    """
    metadata_csv = Path(metadata_csv)
    out_dir = Path(out_dir)
    (out_dir / "arrays").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(str(metadata_csv))
    LOGGER.info("Preprocessing %d slices...", len(df))

    records = []
    vis_saved = 0

    for idx, row in df.iterrows():
        array_path = Path(row["array_path"])
        if not array_path.exists():
            LOGGER.warning("Array not found: '%s'. Skipping.", array_path)
            continue

        hu_array = np.load(str(array_path))
        _, _, normalised, masked = preprocess_slice(
            hu_array,
            window_center=window_center,
            window_width=window_width,
        )
        mask = segmentation_mask(normalised)

        stem = array_path.stem
        np_out = out_dir / "arrays" / (stem + "_prep.npy")
        mask_out = out_dir / "masks" / (stem + "_mask.npy")
        np.save(str(np_out), masked)
        np.save(str(mask_out), mask.astype(np.uint8))

        # Decode synthetic label to integer (0/1)
        raw_label = str(row.get("SyntheticLabel", "")).upper()
        if raw_label == "ANOMALOUS":
            label = 1
        elif raw_label == "NORMAL":
            label = 0
        else:
            # Fallback: use mask area heuristic
            mask_fraction = mask.mean()
            label = int(mask_fraction > 0.15)

        records.append({
            "original_array": str(array_path),
            "preprocessed_array": str(np_out),
            "mask_array": str(mask_out),
            "PatientID": row.get("PatientID", ""),
            "StudyInstanceUID": row.get("StudyInstanceUID", ""),
            "label": label,
        })

        # Save visualisation for first n_vis slices
        if vis_saved < n_vis and figures_dir is not None:
            vis_path = Path(figures_dir) / f"preprocessing_example_{vis_saved}.png"
            label_str = "anomalous" if label == 1 else "normal"
            visualize_preprocessing(
                hu_array,
                out_path=vis_path,
                title=f"Preprocessing — slice {stem} ({label_str})",
                window_center=window_center,
                window_width=window_width,
            )
            vis_saved += 1

    result_df = pd.DataFrame(records)
    labels_csv = out_dir / "labels.csv"
    result_df.to_csv(str(labels_csv), index=False)
    LOGGER.info(
        "Preprocessed %d slices. Labels saved to '%s'.",
        len(result_df),
        labels_csv,
    )
    if not result_df.empty:
        counts = result_df["label"].value_counts().to_dict()
        LOGGER.info("Label distribution: %s", counts)

    return result_df


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Step 2: Preprocess DICOM pixel arrays (windowing, resampling, normalisation)."
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/processed/metadata.csv"),
        help="Path to metadata.csv from parse_dicoms (default: data/processed/metadata.csv)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/preprocessed"),
        help="Output directory for preprocessed arrays (default: data/processed/preprocessed)",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs/figures"),
        help="Directory to save preprocessing visualisations (default: outputs/figures)",
    )
    parser.add_argument(
        "--window-center",
        type=float,
        default=CARDIAC_CENTER,
        help=f"HU window centre (default: {CARDIAC_CENTER})",
    )
    parser.add_argument(
        "--window-width",
        type=float,
        default=CARDIAC_WIDTH,
        help=f"HU window width (default: {CARDIAC_WIDTH})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    args = parse_args()
    preprocess_dataset(
        metadata_csv=args.metadata,
        out_dir=args.out_dir,
        figures_dir=args.figures_dir,
        window_center=args.window_center,
        window_width=args.window_width,
    )
