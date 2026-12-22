import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold


def iter_loso_folds(X: np.ndarray, y: np.ndarray, subject_ids: np.ndarray):
    """
    32-fold Leave-One-Subject-Out (LOSO) generator.
    subject_ids: shape (n_windows,), values in 0..31.
    """
    logo = LeaveOneGroupOut()
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=subject_ids)):
        yield fold, train_idx, test_idx


def get_trial_grouped_80_20(X: np.ndarray, y: np.ndarray, trial_ids: np.ndarray, seed: int = 42):
    """
    Class-stratified, trial-grouped 80:20 split across 1,280 trials (30,720 train / 7,680 test windows).
    All 30 windows of a trial stay together on one side of the split.
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(X, y, groups=trial_ids))
    all_idx = np.arange(len(y))
    train_idx = np.setdiff1d(all_idx, test_idx)
    return train_idx, test_idx
