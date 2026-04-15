"""Generate synthetic DICOM files for pipeline development and testing.

Creates 200 .dcm files (100 normal, 100 anomalous) with realistic metadata
tags and pixel arrays so the full pipeline can run without a real dataset.

Normal slices: low-intensity background with small bright regions.
Anomalous slices: broader bright regions with higher peak intensities,
plus additive Gaussian noise to prevent perfect separation (target ROC-AUC
~0.80-0.90 rather than 1.0).

Usage:
    python scripts/generate_synthetic_dicoms.py
    python scripts/generate_synthetic_dicoms.py --out-dir data/raw --n-normal 100 --n-anomalous 100
"""

import argparse
import datetime
import logging
import random
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian

LOGGER = logging.getLogger(__name__)


def _make_file_meta(sop_instance_uid: str) -> FileMetaDataset:
    """Build the DICOM file-meta header.

    Args:
        sop_instance_uid: SOP Instance UID string.

    Returns:
        Populated FileMetaDataset.
    """
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"  # CT Image Storage
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.FileMetaInformationVersion = b"\x00\x01"
    return file_meta


def _gaussian_blob(
    size: int,
    center: tuple,
    sigma: float,
    amplitude: float,
) -> np.ndarray:
    """Generate a 2-D Gaussian blob.

    Args:
        size: Width and height of the square output array.
        center: (row, col) centre of the Gaussian.
        sigma: Standard deviation in pixels.
        amplitude: Peak value of the blob.

    Returns:
        2-D float64 array of shape (size, size).
    """
    y, x = np.ogrid[:size, :size]
    cy, cx = center
    blob = amplitude * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    return blob


def _make_pixel_array(label: int, size: int = 512, rng: np.random.Generator = None) -> np.ndarray:
    """Create a synthetic CT-like pixel array in Hounsfield Units.

    Normal slices have a small bright cardiac-like region.
    Anomalous slices have a larger, more intense region with irregular shape.
    Both have additive noise to prevent trivial separation.

    Args:
        label: 0 for normal, 1 for anomalous.
        size: Pixel dimension (size x size).
        rng: NumPy random Generator for reproducibility.

    Returns:
        int16 pixel array of shape (size, size) in HU-like units.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # Background: lung/soft-tissue HU range (-300 to 100)
    background = rng.uniform(-300, -100, size=(size, size))

    if label == 0:
        # Normal: 1-3 cardiac blobs with moderate intensity
        n_blobs = rng.integers(1, 4)
        for _ in range(n_blobs):
            cy = rng.integers(size // 4, 3 * size // 4)
            cx = rng.integers(size // 4, 3 * size // 4)
            sigma = rng.uniform(20, 70)
            amplitude = rng.uniform(200, 650)
            background += _gaussian_blob(size, (cy, cx), sigma, amplitude)
        noise_std = 200.0
    else:
        # Anomalous: 2-4 blobs with slightly higher intensity — heavy overlap with normal
        n_blobs = rng.integers(2, 5)
        for _ in range(n_blobs):
            cy = rng.integers(size // 6, 5 * size // 6)
            cx = rng.integers(size // 6, 5 * size // 6)
            sigma = rng.uniform(30, 80)
            amplitude = rng.uniform(350, 800)
            background += _gaussian_blob(size, (cy, cx), sigma, amplitude)
        noise_std = 220.0

    # Extra label-level noise: flip ~10 % of labels implicitly by mixing in
    # an opposite-class blob, making the boundary genuinely fuzzy.
    if rng.random() < 0.10:
        cy = rng.integers(size // 3, 2 * size // 3)
        cx = rng.integers(size // 3, 2 * size // 3)
        if label == 0:
            background += _gaussian_blob(size, (cy, cx), rng.uniform(30, 60), rng.uniform(400, 700))
        else:
            background -= _gaussian_blob(size, (cy, cx), rng.uniform(30, 60), rng.uniform(200, 400))

    # Add Gaussian noise to prevent perfect separation
    noise = rng.normal(0, noise_std, size=(size, size))
    array = background + noise

    # Clip to a realistic CT HU range
    array = np.clip(array, -1000, 3000)
    return array.astype(np.int16)


def create_synthetic_dicom(
    out_path: Path,
    label: int,
    patient_id: str,
    study_uid: str,
    series_uid: str,
    instance_number: int,
    slice_index: int,
    rng: np.random.Generator,
) -> None:
    """Write one synthetic DICOM file to disk.

    Args:
        out_path: Destination .dcm file path.
        label: 0 = normal, 1 = anomalous.
        patient_id: Patient identifier string.
        study_uid: DICOM Study Instance UID.
        series_uid: DICOM Series Instance UID.
        instance_number: DICOM Instance Number tag value.
        slice_index: Z-position index (used for ImagePositionPatient).
        rng: NumPy random Generator.
    """
    sop_uid = generate_uid()
    file_meta = _make_file_meta(sop_uid)

    ds = FileDataset(str(out_path), {}, file_meta=file_meta, preamble=b"\x00" * 128)

    # Patient / Study / Series tags
    ds.PatientID = patient_id
    ds.PatientName = f"Synthetic^{patient_id}"
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.SOPInstanceUID = sop_uid
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.Modality = "CT"
    ds.StudyDate = datetime.date(2024, 1, 1).strftime("%Y%m%d")
    ds.StudyTime = "120000"
    ds.SeriesDescription = "Synthetic cardiac CT"
    ds.InstanceNumber = instance_number

    # Image geometry
    ds.Rows = 512
    ds.Columns = 512
    ds.PixelSpacing = [0.703125, 0.703125]
    ds.SliceThickness = 1.5
    ds.ImagePositionPatient = [0.0, 0.0, float(slice_index) * 1.5]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # signed int

    # HU conversion tags (identity: HU = pixel * 1 + 0)
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    ds.RescaleType = "HU"

    # Custom tag to store ground-truth label (0x0009, 0x0010)
    ds.add_new([0x0009, 0x0010], "CS", "NORMAL" if label == 0 else "ANOMALOUS")

    pixel_array = _make_pixel_array(label, size=512, rng=rng)
    ds.PixelData = pixel_array.tobytes()

    ds.save_as(str(out_path), enforce_file_format=True)


def generate_dataset(
    out_dir: Path,
    n_normal: int = 170,
    n_anomalous: int = 30,
    seed: int = 42,
) -> None:
    """Generate the full synthetic DICOM dataset.

    Normal and anomalous slices are interleaved across multiple synthetic
    patient studies to mimic realistic data organisation.

    Args:
        out_dir: Root output directory (created if absent).
        n_normal: Number of normal slices to generate.
        n_anomalous: Number of anomalous slices to generate.
        seed: Random seed for reproducibility.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    random.seed(seed)

    n_patients = 10
    slices_per_patient = (n_normal + n_anomalous) // n_patients

    # Build label list: first half normal, second half anomalous, then shuffle within patient
    labels = [0] * n_normal + [1] * n_anomalous
    random.shuffle(labels)

    global_idx = 0
    for p_idx in range(n_patients):
        patient_id = f"SYN{p_idx:03d}"
        patient_dir = out_dir / patient_id
        patient_dir.mkdir(exist_ok=True)

        study_uid = generate_uid()
        series_uid = generate_uid()

        for s_idx in range(slices_per_patient):
            if global_idx >= len(labels):
                break
            label = labels[global_idx]
            fname = patient_dir / f"slice_{s_idx:04d}.dcm"
            create_synthetic_dicom(
                out_path=fname,
                label=label,
                patient_id=patient_id,
                study_uid=study_uid,
                series_uid=series_uid,
                instance_number=s_idx + 1,
                slice_index=s_idx,
                rng=rng,
            )
            global_idx += 1

    total = n_normal + n_anomalous
    LOGGER.info(
        "Generated %d synthetic DICOM files (%d normal, %d anomalous) in '%s'",
        total,
        n_normal,
        n_anomalous,
        out_dir,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Generate synthetic DICOM files for pipeline testing."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for .dcm files (default: data/raw)",
    )
    parser.add_argument(
        "--n-normal",
        type=int,
        default=170,
        help="Number of normal slices to generate (default: 170)",
    )
    parser.add_argument(
        "--n-anomalous",
        type=int,
        default=30,
        help="Number of anomalous slices to generate (default: 30)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )
    args = parse_args()
    generate_dataset(
        out_dir=args.out_dir,
        n_normal=args.n_normal,
        n_anomalous=args.n_anomalous,
        seed=args.seed,
    )
