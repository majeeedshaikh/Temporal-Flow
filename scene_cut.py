import numpy as np
import cv2


def mse(frame0: np.ndarray, frame1: np.ndarray) -> float:
    diff = frame0.astype(np.float32) - frame1.astype(np.float32)
    return float((diff ** 2).mean())


def histogram_correlation(frame0: np.ndarray, frame1: np.ndarray) -> float:
    """Returns correlation in [-1, 1]; values close to 1 mean similar frames."""
    corr = 0.0
    for ch in range(3):
        h0 = cv2.calcHist([frame0], [ch], None, [256], [0, 256])
        h1 = cv2.calcHist([frame1], [ch], None, [256], [0, 256])
        corr += cv2.compareHist(h0, h1, cv2.HISTCMP_CORREL)
    return corr / 3.0


def is_scene_cut(
    frame0: np.ndarray,
    frame1: np.ndarray,
    mse_threshold: float = 1500.0,
    use_histogram: bool = False,
    hist_threshold: float = 0.6,
) -> bool:
    """
    Returns True if frame0 and frame1 are from different scenes.

    Primary method: MSE (fast, GPU-friendly numpy).
    Fallback: histogram correlation when use_histogram=True.
    """
    if use_histogram:
        return histogram_correlation(frame0, frame1) < hist_threshold
    return mse(frame0, frame1) > mse_threshold
