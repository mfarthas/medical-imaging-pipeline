"""Step 1 — Parse DICOM files and extract metadata + pixel arrays.

Walks data/raw/ recursively, reads every .dcm file with pydicom, converts
pixel data to float32 HU values, saves arrays as .npy files, and writes a
metadata summary CSV.

Usage:
    python scripts/parse_dicoms.py
    python scripts/parse_dicoms.py --raw-dir data/raw --out-dir data/processed
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from pydicom.errors import InvalidDicomError

LOGGER = logging.getLogger(__name__)


def pixel_array_to_hu(ds: pydicom.Dataset) -> np.ndarray:
    """Convert a DICOM pixel array to Hounsfield Units (HU).

    Applies the affine transformation:
        HU = pixel_value * RescaleSlope + RescaleIntercept

    Args:
        ds: A pydicom Dataset with PixelData, RescaleSlope, and RescaleIntercept.

    Returns:
        float32 array of HU values with the same spatial shape as the pixel array.
    """
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + intercept


def extract_metadata(ds: pydicom.Dataset, dcm_path: Path) -> dict:
    """Pull relevant DICOM tags into a flat dictionary.

    Args:
        ds: Loaded pydicom Dataset.
        dcm_path: Path to the source .dcm file (stored for traceability).

    Returns:
        Dictionary with one entry per metadata field.
    """
    def _get(tag, default=""):
        val = getattr(ds, tag, default)
        return str(val) if val is not None else default

    pixel_spacing = getattr(ds, "PixelSpacing", None)
    if pixel_spacing is not None:
        ps_row, ps_col = float(pixel_spacing[0]), float(pixel_spacing[1])
    else:
        ps_row = ps_col = None

    ipp = getattr(ds, "ImagePositionPatient", None)
    ipp_str = ",".join(str(v) for v in ipp) if ipp is not None else ""

    # Ground-truth label stored by the synthetic generator (tag 0009,0010)
    label_tag = ds.get([0x0009, 0x0010], None)
    label_str = str(label_tag.value) if label_tag is not None else ""

    return {
        "file_path": str(dcm_path),
        "PatientID": _get("PatientID"),
        "StudyInstanceUID": _get("StudyInstanceUID"),
        "SeriesInstanceUID": _get("SeriesInstanceUID"),
        "SOPInstanceUID": _get("SOPInstanceUID"),
        "StudyDate": _get("StudyDate"),
        "Modality": _get("Modality"),
        "SliceThickness": float(getattr(ds, "SliceThickness", 0.0) or 0.0),
        "PixelSpacing_row": ps_row,
        "PixelSpacing_col": ps_col,
        "ImagePositionPatient": ipp_str,
        "Rows": int(getattr(ds, "Rows", 0)),
        "Columns": int(getattr(ds, "Columns", 0)),
        "RescaleSlope": float(getattr(ds, "RescaleSlope", 1.0) or 1.0),
        "RescaleIntercept": float(getattr(ds, "RescaleIntercept", 0.0) or 0.0),
        "SyntheticLabel": label_str,
    }


def parse_dicoms(
    raw_dir: Path,
    out_dir: Path,
) -> pd.DataFrame:
    """Parse all .dcm files under raw_dir and persist arrays + metadata.

    Args:
        raw_dir: Root directory to search for .dcm files recursively.
        out_dir: Output base directory.  Arrays go to out_dir/arrays/,
                 metadata CSV to out_dir/metadata.csv.

    Returns:
        DataFrame containing one row per successfully parsed DICOM file.
    """
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    arrays_dir = out_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    dcm_files = sorted(raw_dir.rglob("*.dcm"))
    if not dcm_files:
        LOGGER.warning("No .dcm files found under '%s'.", raw_dir)
        return pd.DataFrame()

    LOGGER.info("Found %d DICOM files.  Parsing...", len(dcm_files))

    records = []
    failed = 0

    for dcm_path in dcm_files:
        try:
            ds = pydicom.dcmread(str(dcm_path))
        except (InvalidDicomError, Exception) as exc:
            LOGGER.warning("Could not read '%s': %s", dcm_path, exc)
            failed += 1
            continue

        if not hasattr(ds, "PixelData"):
            LOGGER.debug("Skipping '%s': no PixelData.", dcm_path)
            continue

        try:
            hu_array = pixel_array_to_hu(ds)
        except Exception as exc:
            LOGGER.warning("Pixel conversion failed for '%s': %s", dcm_path, exc)
            failed += 1
            continue

        meta = extract_metadata(ds, dcm_path)

        # Save array using SOPInstanceUID as filename for uniqueness
        sop_uid = meta["SOPInstanceUID"] or dcm_path.stem
        npy_name = sop_uid.replace(".", "_") + ".npy"
        npy_path = arrays_dir / npy_name
        np.save(str(npy_path), hu_array)
        meta["array_path"] = str(npy_path)

        records.append(meta)

    df = pd.DataFrame(records)

    if not df.empty:
        csv_path = out_dir / "metadata.csv"
        df.to_csv(str(csv_path), index=False)
        LOGGER.info("Saved metadata to '%s'.", csv_path)

    # Summary
    LOGGER.info(
        "Parsed %d slices successfully (%d failed).",
        len(records),
        failed,
    )
    if not df.empty:
        LOGGER.info("Unique studies:  %d", df["StudyInstanceUID"].nunique())
        LOGGER.info("Unique patients: %d", df["PatientID"].nunique())
        modalities = df["Modality"].value_counts().to_dict()
        LOGGER.info("Modality distribution: %s", modalities)
        if "SyntheticLabel" in df.columns:
            label_dist = df["SyntheticLabel"].value_counts().to_dict()
            LOGGER.info("Label distribution: %s", label_dist)

    return df


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Step 1: Parse DICOM files, extract metadata and HU pixel arrays."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Root directory containing .dcm files (default: data/raw)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for arrays and metadata (default: data/processed)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    args = parse_args()
    parse_dicoms(raw_dir=args.raw_dir, out_dir=args.out_dir)
