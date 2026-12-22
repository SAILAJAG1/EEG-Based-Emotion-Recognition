#!/usr/bin/env python3
"""Class-wise ROI statistics (replaces Table 3.1 F values) from results/features.npz.
Features are averaged within subject and class first, so windows are not treated as independent."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FREQ_BANDS, ROIS

d = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/features.npz")
X, y, subj = d["X_roi"], d["y"], d["subject"]
# X is z-scored per subject, so means are in z units, not dB
subjects = [s for s in np.unique(subj) if all(((subj == s) & (y == c)).any() for c in range(3))]
M = np.array([[X[(subj == s) & (y == c)].mean(axis=0) for c in range(3)] for s in subjects])
names = [f"{r}_{b}" for r in ROIS for b in FREQ_BANDS]
print(f"subjects with all three classes: {len(subjects)}")
print("feature,negative_z,neutral_z,positive_z,friedman_chi2,p_bonferroni")
for j, name in enumerate(names):
    stat, p = friedmanchisquare(M[:, 0, j], M[:, 1, j], M[:, 2, j])
    m = M[:, :, j].mean(axis=0)
    print(f"{name},{m[0]:.3f},{m[1]:.3f},{m[2]:.3f},{stat:.2f},{min(p * len(names), 1):.4g}")
