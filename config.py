from pathlib import Path

DATA_DIR = Path("data/deap")
OUTPUT_DIR = Path("results")

SAM_THRESHOLDS = {
    "negative": (1.0, 4.5),   # 1.0 <= y < 4.5  -> Class 0
    "neutral":  (4.5, 5.5),   # 4.5 <= y <= 5.5 -> Class 1
    "positive": (5.5, 9.0),   # 5.5 < y <= 9.0  -> Class 2
}

FREQ_BANDS = {
    # delta (0.5-4 Hz) omitted: DEAP preprocessed .dat files are already band-passed to 4-45 Hz
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta":  (12.0, 30.0),
    "gamma": (30.0, 45.0),
}

ROIS = ["vmPFC", "dlPFC", "ACC"]  
SAMPLING_RATE = 128              # Hz (downsampled from 512 Hz)
TRIAL_DURATION_SEC = 60          # 60s stimulus (after 3s pre-trial baseline)
WINDOW_SEC = 2.0                 # 256 samples/window -> 30 windows/trial -> 38,400 total windows
WINDOWS_PER_TRIAL = int(TRIAL_DURATION_SEC / WINDOW_SEC)
N_SUBJECTS = 32
N_TRIALS_PER_SUBJECT = 40
SEEDS = [42, 101, 202, 303, 404]

N_BANDS = len(FREQ_BANDS)
N_FEATURES = len(ROIS) * N_BANDS      # 12 with four bands
N_SCALP_FEATURES = 32 * N_BANDS       # 128 with four bands
