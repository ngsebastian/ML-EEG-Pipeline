# ML-EEG-Pipeline

EEG case-study pipeline on the Bonn University dataset (Andrzejak et al., 2001), classifying healthy, interictal, and ictal EEG segments and explaining the results with SHAP.

## Requirements

- Python 3.14+
- pip

Install dependencies:

```bash
python3 -m pip install numpy scipy scikit-learn matplotlib PyWavelets shap
```

## Data setup

Download the Bonn EEG dataset and arrange it as follows:

| Bonn Set | Meaning | Folder | File pattern |
|----------|---------|--------|--------------|
| A | Healthy, eyes open | `datasets/A/` | `Z*.txt` |
| B | Healthy, eyes closed | `datasets/B/` | `O*.txt` |
| C | Interictal, contralateral | `datasets/C/` | `N*.TXT` (uppercase extension) |
| D | Interictal, within epileptogenic zone | `datasets/E/D/` | `F*.txt` |
| E | Ictal (seizure) | `datasets/E/` | `S*.txt` |

Note that Set D is nested inside `datasets/E/D/`, not a top-level folder, and Set C uses an uppercase `.TXT` extension.

## Running

```bash
python3 eeg_pipeline.py
```

The full run takes roughly 2-5 minutes and writes all outputs to the project root:

- `feature_matrix.csv` — 500 x 30 extracted feature matrix
- `results_summary.md` — classification results and commentary
- `figures/` — sanity checks, confusion matrices, SHAP importance, and sliding-window plots

## What it does

The pipeline runs sequentially through data loading, preprocessing (z-score normalisation), feature extraction (time-domain/Hjorth, PSD band power, wavelet energy/entropy, nonlinear entropy measures), four classification tasks evaluated with 5-fold stratified cross-validation, SHAP-based explainability, a sliding-window trajectory analysis, and a set of borderline case vignettes.

### Classification tasks

1. **A vs E** — sanity check (near-ceiling accuracy expected)
2. **(A+B) vs D** — primary result: healthy vs interictal epileptogenic zone
3. **A vs D vs E** — three-class diagnostic spectrum
4. **C vs D** — interictal contralateral vs interictal epileptogenic zone (hardest task)

## Limitations

This is an illustrative case study, not a validated clinical tool. The dataset has no subject IDs, so no subject-level generalisation claims are made.
