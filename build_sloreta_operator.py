#!/usr/bin/env python3
"""Build vmPFC / dlPFC / ACC sLORETA operators on the fsaverage template with MNE.
NOT YET RUN: needs a download of fsaverage. Check the printed source counts and label names."""
import sys
from pathlib import Path
import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sloreta import localization_error, sloreta_operator

# DEAP preprocessed channel order
CH = ("Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz "
      "Fp2 AF4 Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2").split()
AREAS = {"vmPFC": (10, 11), "dlPFC": (9, 46), "ACC": (24, 32)}

fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=True))
subjects_dir = fs_dir.parent
info = mne.create_info(CH, 128.0, "eeg")
info.set_montage("standard_1020")
fwd = mne.make_forward_solution(info, trans="fsaverage",
                                src=fs_dir / "bem" / "fsaverage-ico-5-src.fif",
                                bem=fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif", eeg=True, meg=False)
fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)
L = fwd["sol"]["data"]
labels = mne.read_labels_from_annot("fsaverage", "PALS_B12_Brodmann", "both", subjects_dir=subjects_dir)

lh, rh = (s["vertno"] for s in fwd["src"])
index = {("lh", v): i for i, v in enumerate(lh)}
index.update({("rh", v): len(lh) + i for i, v in enumerate(rh)})

W = sloreta_operator(L)
ops = {}
for roi, areas in AREAS.items():
    rows = sorted({index[(lb.hemi, v)] for lb in labels for v in lb.vertices
                   if any(lb.name == f"Brodmann.{a}-{lb.hemi}" for a in areas) and (lb.hemi, v) in index})
    if not rows:
        raise RuntimeError(f"No sources for {roi}; available labels: {[l.name for l in labels]}")
    ops[roi] = W[rows].astype(np.float32)
    print(roi, len(rows), "sources")

out = Path("assets"); out.mkdir(exist_ok=True)
np.savez_compressed(out / "sloreta_roi_operators.npz", **ops)

pos = fwd["source_rr"] * 1000
keep = np.arange(0, L.shape[1], 10)          # every 10th source as a simulated dipole
for snr_db in (None, 10):
    # peak search is over all sources; report errors for the sampled dipoles
    err = localization_error(L, pos, snr_db=snr_db)[keep]
    print(f"Localisation error, SNR={snr_db} dB: {err.mean():.1f} +/- {err.std():.1f} mm")
