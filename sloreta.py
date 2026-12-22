"""sLORETA inverse operator from a lead field (Pascual-Marqui, 2002), fixed source orientations."""
import numpy as np


def sloreta_operator(leadfield: np.ndarray, snr: float = 3.0) -> np.ndarray:
    """leadfield: (n_channels, n_sources). Returns W of shape (n_sources, n_channels)."""
    n_ch = leadfield.shape[0]
    H = np.eye(n_ch) - np.ones((n_ch, n_ch)) / n_ch          # average reference
    K = H @ leadfield
    gram = K @ K.T
    alpha = np.trace(gram) / (n_ch - 1) / snr**2
    T = K.T @ np.linalg.pinv(gram + alpha * H)
    var = np.einsum("ij,ji->i", T, K)                        # diagonal of resolution matrix
    return (T / np.sqrt(var)[:, None]) @ H


def localization_error(leadfield, positions_mm, snr_db=None, n_trials=1, snr=3.0, seed=0):
    """Distance (mm) between each simulated point source and the reconstructed peak."""
    rng = np.random.default_rng(seed)
    W = sloreta_operator(leadfield, snr)
    K = leadfield - leadfield.mean(axis=0)
    errors = []
    for _ in range(n_trials):
        phi = K.copy()
        if snr_db is not None:
            noise = rng.standard_normal(K.shape)
            noise *= np.linalg.norm(K, axis=0) / np.linalg.norm(noise, axis=0) * 10 ** (-snr_db / 20)
            phi += noise
        peak = np.argmax(np.abs(W @ phi), axis=0)
        errors.append(np.linalg.norm(positions_mm[peak] - positions_mm, axis=1))
    return np.concatenate(errors)
