from pathlib import Path
import numpy as np
from scipy.signal import welch
from .config import FREQ_BANDS, ROIS


def load_or_build_sloreta_roi_operator(operator_path: Path | None = None, n_channels: int = 32) -> dict[str, np.ndarray]:
    """
    Loads precomputed sLORETA inverse ROI projection operators (shape: [n_voxels_roi, 32])
    for vmPFC (412 voxels), dlPFC (538 voxels), and ACC (324 voxels).
    """
    if operator_path is None or not Path(operator_path).exists():
        raise FileNotFoundError(
            f"sLORETA operator not found: {operator_path}. Build it with "
            "scripts/build_sloreta_operator.py. No random or placeholder operator is used."
        )
    data = np.load(operator_path)
    ops = {roi: data[roi] for roi in ROIS}
    for roi, W in ops.items():
        if W.ndim != 2 or W.shape[1] != n_channels:
            raise ValueError(f"{roi}: expected (n_voxels, {n_channels}), got {W.shape}")
    return ops


def project_to_rois(scalp_window: np.ndarray, roi_spatial_filters: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    scalp_window: (32, 256)
    roi_spatial_filters: dict mapping ROI name ('vmPFC', 'dlPFC', 'ACC') to
        precomputed standardized sLORETA ROI projection matrix W_roi of shape (n_voxels_roi, 32).
    Returns dict of ROI time series, each with shape (n_voxels_roi, 256).
    """
    return {roi: W_roi @ scalp_window for roi, W_roi in roi_spatial_filters.items()}


def compute_15d_roi_log_psd(scalp_window: np.ndarray, roi_spatial_filters: dict[str, np.ndarray], fs: int = 128) -> np.ndarray:
    """
    Computes 15 log Welch PSD features (3 ROIs x 5 canonical frequency bands) for one 2.0s window.
    """
    roi_signals = project_to_rois(scalp_window, roi_spatial_filters)
    features = []
    for roi in ROIS:
        sig = roi_signals[roi]
        # PSD per voxel, then average: averaging signed signals first would cancel opposite dipoles
        freqs, psd = welch(sig, fs=fs, nperseg=min(256, sig.shape[-1]), axis=-1)
        psd = psd.mean(axis=0)
        for _, (f_low, f_high) in FREQ_BANDS.items():
            mask = (freqs >= f_low) & (freqs <= f_high)
            band_power = np.maximum(np.trapezoid(psd[mask], freqs[mask]), 1e-12)
            features.append(10.0 * np.log10(band_power))
    return np.asarray(features, dtype=np.float32)
