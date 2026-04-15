"""Shared utility functions for the medical imaging pipeline."""

import logging
from pathlib import Path

import numpy as np


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the root logger.

    Args:
        level: Logging level (default: INFO).

    Returns:
        Configured logger instance.
    """
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=level,
    )
    return logging.getLogger(__name__)


def ensure_dir(path: Path) -> Path:
    """Create directory and all parents if they do not exist.

    Args:
        path: Directory path to create.

    Returns:
        The same path, guaranteed to exist.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def hu_window(array: np.ndarray, center: float, width: float) -> np.ndarray:
    """Apply Hounsfield Unit windowing and normalise to [0, 1].

    Clips the input array to [center - width/2, center + width/2], then
    linearly rescales the result to the [0, 1] range.

    Args:
        array: Input array in HU values (float32).
        center: Window center in HU.
        width: Window width in HU.

    Returns:
        Windowed and normalised array of the same shape, dtype float32.
    """
    low = center - width / 2.0
    high = center + width / 2.0
    windowed = np.clip(array, low, high)
    return ((windowed - low) / (high - low)).astype(np.float32)


def zscore_normalise(array: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalise an array per-slice.

    Args:
        array: 2-D float array representing a single slice.
        eps: Small constant to avoid division by zero.

    Returns:
        Normalised array of the same shape, dtype float32.
    """
    mean = array.mean()
    std = array.std()
    return ((array - mean) / (std + eps)).astype(np.float32)


def segmentation_mask(normalised: np.ndarray, threshold: float = 0.6) -> np.ndarray:
    """Produce a binary mask of high-density regions.

    Thresholds a z-score-normalised array to isolate voxels that likely
    correspond to cardiac or vascular tissue.

    Args:
        normalised: Z-score normalised 2-D float array.
        threshold: Threshold value above which a pixel is considered tissue.

    Returns:
        Boolean mask of the same spatial shape.
    """
    return normalised > threshold


def extract_features(preprocessed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract a fixed-length feature vector from one preprocessed slice.

    Features (20 total):
      - 7 global statistics: mean, std, min, max, p25, p75, p50
      - 2 mask-region statistics: mean and std of pixels inside the mask
      - 1 mask area fraction
      - 10 histogram bins over the full array

    Args:
        preprocessed: 2-D float array (z-score normalised, mask applied).
        mask: Boolean 2-D mask of the same shape.

    Returns:
        1-D float32 feature vector of length 20.
    """
    flat = preprocessed.ravel()

    # Global statistics
    global_stats = np.array([
        flat.mean(),
        flat.std(),
        flat.min(),
        flat.max(),
        np.percentile(flat, 25),
        np.percentile(flat, 75),
        np.percentile(flat, 50),
    ], dtype=np.float32)

    # Mask-region statistics
    masked_pixels = preprocessed[mask]
    if masked_pixels.size > 0:
        mask_stats = np.array([masked_pixels.mean(), masked_pixels.std()], dtype=np.float32)
    else:
        mask_stats = np.zeros(2, dtype=np.float32)

    # Mask area fraction
    mask_area = np.array([mask.mean()], dtype=np.float32)

    # Histogram
    hist, _ = np.histogram(flat, bins=10, density=True)
    hist = hist.astype(np.float32)

    return np.concatenate([global_stats, mask_stats, mask_area, hist])
