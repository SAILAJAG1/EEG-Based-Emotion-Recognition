# EEG-BASED EMOTIONAL DECISION-MAKING AND MENTAL HEALTH ANALYSIS USING ADVANCED DEEP LEARNING TECHNIQUES

A lightweight, interpretable, and real-time capable EEG emotion (valence) recognition pipeline evaluated on the **DEAP (Database for Emotion Analysis using Physiological Signals)** dataset. This repository accompanies the doctoral thesis work (*Sailaja G., Roll No. 22202R010043*) and implements cortical source-space feature extraction via **standardized Low-Resolution Brain Electromagnetic Tomography (sLORETA)** combined with **Regularized XGBoost + TreeSHAP** and a **Parallel LGN Hybrid (`LSTM-128 + GRU-128 + DNN`)** deep temporal classifier.

---

## Key Highlights & Contributions

- **Cortical Source-Space Dimensionality Reduction (90.625% Compression):** Projects 32-channel scalp EEG into cortical source space via sLORETA and extracts log Welch Power Spectral Density (PSD) features across **3 affective Regions of Interest (ROIs)**—**vmPFC**, **dlPFC**, and **ACC**—and **5 canonical frequency bands** ($\delta, \theta, \alpha, \beta, \gamma$), reducing the feature space from $32 \times 5 = 160$ scalp features to **15 source-localized features**.
- **Leakage-Free Evaluation Protocols:** Enforces strict separation across both **32-fold Leave-One-Subject-Out (LOSO)** cross-validation and **trial-grouped, class-stratified 80:20** evaluation ($1,280$ trials; $30,720$ training / $7,680$ testing windows), preventing trial and window leakage.
- **Interpretable & Ultra-Low-Latency Tabular Modeling:** Regularized XGBoost paired with **TreeSHAP** achieves sub-millisecond single-window inference while attributing predictions directly to neurophysiologically meaningful prefrontal and cingulate rhythms.
- **Parallel Recurrent Temporal Modeling (LGN Hybrid):** Fuses parallel **LSTM (128 units)** and **GRU (128 units)** sequence encoders with Batch Normalization, Dropout ($p = 0.3$), and a 64-unit ReLU Dense head to capture both long-term and rapid affective state transitions across $30 \times 2.0\text{ s}$ trial windows.

---

## Dataset & Preprocessing Pipeline

### 1. DEAP Dataset Configuration
- **Subjects & Trials:** $32$ participants $\times$ $40$ one-minute music-video stimulus trials = $1,280$ trials.
- **Sampling & Segmentation:** Downsampled to $f_s = 128\text{ Hz}$ and segmented into non-overlapping **$2.0\text{ s}$ windows** ($256\text{ samples/window}$), yielding $30\text{ windows/trial}$ and **$38,400\text{ total windows}$**.
- **3-Class Valence Labeling (SAM Scale $[1, 9]$):**
  - **Class 0 (Negative):** $1.0 \le y < 4.5$
  - **Class 1 (Neutral):** $4.5 \le y \le 5.5$
  - **Class 2 (Positive):** $5.5 < y \le 9.0$

### 2. Signal Conditioning & Source Projection
1. **Band-Pass Filtering:** Zero-phase 4th-order Butterworth filter ($4.0\text{--}45.0\text{ Hz}$) to remove DC drift and high-frequency line/EMG noise.
2. **Artifact Rejection:** Independent Component Analysis (ICA) to suppress ocular (EOG) and muscular (EMG) artifacts.
3. **Subject-Wise Normalization:** Per-subject $z$-score standardization to mitigate inter-subject baseline amplitude variability.
4. **sLORETA Inverse Projection & ROI PSD:** Standardized inverse projection onto cortical voxels masked to **vmPFC**, **dlPFC**, and **ACC**, followed by Welch log-PSD integration across:
   - $\delta$ ($0.5\text{--}4.0\text{ Hz}$)
   - $\theta$ ($4.0\text{--}8.0\text{ Hz}$)
   - $\alpha$ ($8.0\text{--}12.0\text{ Hz}$)
   - $\beta$ ($12.0\text{--}30.0\text{ Hz}$)
   - $\gamma$ ($30.0\text{--}45.0\text{ Hz}$)

---

## Repository Structure

```text
eeg-valence-sloreta-lgn/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   └── deap/.gitkeep
├── results/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── config.py              # DEAP paths, SAM valence thresholds, band & ROI definitions
│   ├── preprocessing.py       # 128 Hz windowing (38,400 x 2.0s), filtering, ICA, z-score
│   ├── sloreta_roi.py         # sLORETA inverse projection & vmPFC/dlPFC/ACC 15D feature extraction
│   ├── splits.py              # 32-fold LOSO CV & trial-grouped 80:20 split (no leakage)
│   ├── train_xgboost.py       # Regularized XGBoost, TreeSHAP importance & latency profiling
│   └── train_lgn_hybrid.py    # LSTM-128, GRU-128, DNN, EEGNet & LGN Hybrid (BN + 0.3 Dropout)
└── scripts/
    └── run_all_experiments.py # End-to-end multi-seed execution, Wilcoxon tests & reporting
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/eeg-valence-sloreta-lgn.git
   cd eeg-valence-sloreta-lgn
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### 1. Quick Smoke Test (No DEAP Files Required)
Verify that all dependencies, sLORETA ROI projections, XGBoost + TreeSHAP, and the LGN Hybrid network run cleanly:
```bash
python scripts/run_all_experiments.py --demo --output_dir results_demo/
```

### 2. Full Benchmark Suite on DEAP
Download the preprocessed Python `.dat` files (`s01.dat` – `s32.dat`) from the official [DEAP Dataset Portal](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) and place them inside `data/deap/`. Then run:

```bash
python scripts/run_all_experiments.py --data_dir data/deap --output_dir results/
```

---

## Model Architectures & Hyperparameters

### Regularized XGBoost (Window-Level 15D Features)
- **Objective:** `multi:softprob` (`num_class=3`, `eval_metric="mlogloss"`)
- **Hyperparameters:** `n_estimators=500`, `learning_rate=0.05`, `max_depth=6`, `reg_lambda=1.5`, `gamma=0.20`
- **Explainability:** Exact **TreeSHAP** global and per-class feature attributions across the 15 ROI-band predictors.

### LGN Hybrid Network (Sequence-Level $30 \times 15$ Trial Sequences)
```text
Input (30 time windows x 15 sLORETA ROI-Band features)
 ├──► Branch A: LSTM (128 units) ──► BatchNorm ──► Dropout (0.3) ──┐
 └──► Branch B: GRU  (128 units) ──► BatchNorm ──► Dropout (0.3) ──┼──► Concatenate
                                                                        │
      Softmax (3 classes) ◄── Dropout (0.3) ◄── BatchNorm ◄── Dense (64, ReLU) ◄── Dropout (0.3) ◄── BatchNorm
```
- **Baselines Included:** Standalone `LSTM-128`, `GRU-128`, `DNN`, `EEGNet`, `SVM (RBF)`, `kNN`, and `Random Forest`.
- **Statistical Validation:** Paired two-sided **Wilcoxon signed-rank tests** across 32 LOSO subject folds and multi-seed runs.

---

## Citation

If you use this codebase or methodology in your research, please cite the accompanying thesis:

```bibtex
@phdthesis{sailaja_sloreta_lgn_eeg,
  author  = {Sailaja, G.},
  title   = {EEG-BASED EMOTIONAL DECISION-MAKING AND MENTAL HEALTH ANALYSIS USING ADVANCED DEEP LEARNING TECHNIQUES},
  note    = {Roll No. 22202R010043},
  year    = {2026}
}
```

## Acknowledgments
- **DEAP Dataset:** Koelstra et al., *"DEAP: A Database for Emotion Analysis Using Physiological Signals,"* IEEE Transactions on Affective Computing, 2012.
- **sLORETA:** Pascual-Marqui, *"Standardized low-resolution brain electromagnetic tomography (sLORETA): technical details,"* Methods and Findings in Experimental and Clinical Pharmacology, 2002.
