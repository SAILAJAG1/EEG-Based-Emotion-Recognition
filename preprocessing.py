import numpy as np
from scipy.signal import butter, filtfilt


def map_valence_to_class(score: float) -> int:
    if 1.0 <= score < 4.5:
        return 0  # Negative
    elif 4.5 <= score <= 5.5:
        return 1  # Neutral
    elif 5.5 < score <= 9.0:
        return 2  # Positive
    raise ValueError(f"Valence rating out of range [1, 9]: {score}")


def bandpass_filter(data: np.ndarray, low: float = 4.0, high: float = 45.0, fs: int = 128, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, data, axis=-1)


def extract_non_overlapping_windows(stimulus_eeg: np.ndarray, fs: int = 128, win_sec: float = 2.0) -> np.ndarray:
    """
    stimulus_eeg: shape (n_channels, n_samples), e.g., (32, 7680) for 60s at 128 Hz.
    Returns shape (n_windows, n_channels, win_samples), e.g., (30, 32, 256).
    """
    win_samples = int(fs * win_sec)
    n_windows = stimulus_eeg.shape[-1] // win_samples
    trimmed = stimulus_eeg[:, : n_windows * win_samples]
    return trimmed.reshape(stimulus_eeg.shape[0], n_windows, win_samples).transpose(1, 0, 2)


def zscore_per_subject(X_subj: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = X_subj.mean(axis=0, keepdims=True)
    std = X_subj.std(axis=0, keepdims=True) + eps
    return (X_subj - mean) / std
