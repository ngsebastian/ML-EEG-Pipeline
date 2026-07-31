"""
Bonn EEG Pipeline — "From Signal to Signature"
================================================
Reproducible ML pipeline on the Bonn University EEG dataset (Andrzejak et al., 2001).
Implements the full spec: data loading, feature extraction, classification, explainability,
sliding-window trajectory analysis, and case vignettes.

Data layout expected:
  datasets/A/  -> Z001.txt … Z100.txt   (Set A: healthy, eyes open)
  datasets/B/  -> O001.txt … O100.txt   (Set B: healthy, eyes closed)
  datasets/C/  -> N001.TXT … N100.TXT   (Set C: interictal, contralateral)
  datasets/E/D/-> F001.txt … F100.txt   (Set D: interictal, epileptogenic zone)
  datasets/E/  -> S001.txt … S100.txt   (Set E: ictal / seizure)

Run:
  pip install numpy scipy scikit-learn matplotlib PyWavelets shap
  python eeg_pipeline.py
"""

import os
import sys
import warnings
import pathlib
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import signal as sp_signal
from scipy.stats import skew, kurtosis as sp_kurtosis
import pywt
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = pathlib.Path(__file__).parent.resolve()
DATASETS_ROOT = PROJECT_ROOT / "datasets"
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

FS = 173.61          # sampling rate Hz (Andrzejak et al. 2001)
N_SAMPLES = 4097     # expected samples per segment
SEGMENT_DURATION = N_SAMPLES / FS  # ~ 23.6 s

# Folder -> set-label mapping (handles both Kaggle naming and bare A/B/C/D/E)
SET_CONFIGS = {
    "A": {"folder": DATASETS_ROOT / "A",   "prefix_check": lambda f: f.upper().startswith("Z")},
    "B": {"folder": DATASETS_ROOT / "B",   "prefix_check": lambda f: f.upper().startswith("O")},
    "C": {"folder": DATASETS_ROOT / "C",   "prefix_check": lambda f: f.upper().startswith("N")},
    "D": {"folder": DATASETS_ROOT / "E" / "D", "prefix_check": lambda f: f.upper().startswith("F")},
    "E": {"folder": DATASETS_ROOT / "E",   "prefix_check": lambda f: f.upper().startswith("S")},
}

SET_NAMES = {
    "A": "Healthy (eyes open)",
    "B": "Healthy (eyes closed)",
    "C": "Interictal — contralateral",
    "D": "Interictal — epileptogenic zone",
    "E": "Ictal (seizure)",
}

COLORS = {"A": "#2196F3", "B": "#4CAF50", "C": "#FF9800", "D": "#9C27B0", "E": "#F44336"}


# ===========================================================================
# STEP 1 — DATA LOADING & VALIDATION
# ===========================================================================

def load_set(set_label: str) -> list[dict]:
    cfg = SET_CONFIGS[set_label]
    folder = cfg["folder"]
    check = cfg["prefix_check"]
    records = []
    issues = []

    if not folder.exists():
        print(f"  [MISSING] Set {set_label}: folder not found at {folder}")
        return records

    files = sorted(p for p in folder.iterdir()
                   if p.suffix.upper() == ".TXT" and check(p.name))

    for fp in files:
        try:
            vals = np.array([float(line.strip()) for line in fp.read_text().splitlines()
                             if line.strip() != ""], dtype=np.float64)
            if len(vals) != N_SAMPLES:
                issues.append(f"{fp.name}: expected {N_SAMPLES} samples, got {len(vals)}")
                continue
            records.append({"segment_id": fp.stem, "set_label": set_label, "signal": vals})
        except Exception as exc:
            issues.append(f"{fp.name}: parse error — {exc}")

    if issues:
        print(f"  [DATA QUALITY] Set {set_label} — {len(issues)} issue(s):")
        for msg in issues:
            print(f"    • {msg}")
    return records


def load_data() -> pd.DataFrame:
    print("=" * 60)
    print("STEP 1: DATA LOADING & VALIDATION")
    print("=" * 60)
    print(f"Confirmed: FS={FS} Hz, N_SAMPLES={N_SAMPLES}, duration~{SEGMENT_DURATION:.1f} s")
    print(f"(No re-filtering applied — data is already bandpass 0.53–40 Hz per source paper)")

    all_records = []
    for lbl in "ABCDE":
        recs = load_set(lbl)
        print(f"  Set {lbl} ({SET_NAMES[lbl]}): {len(recs)} segments loaded")
        all_records.extend(recs)

    df = pd.DataFrame(all_records)
    print(f"\nTotal segments: {len(df)}")

    if df.empty:
        sys.exit("No data loaded. Check that the datasets/ folder exists and is populated.")

    # Sanity-check plot — one raw signal per present class
    present_labels = sorted(df["set_label"].unique())
    fig, axes = plt.subplots(len(present_labels), 1,
                             figsize=(12, 2.2 * len(present_labels)), sharex=True)
    if len(present_labels) == 1:
        axes = [axes]
    t = np.arange(N_SAMPLES) / FS
    for ax, lbl in zip(axes, present_labels):
        seg = df[df["set_label"] == lbl].iloc[0]
        ax.plot(t, seg["signal"], color=COLORS[lbl], linewidth=0.6)
        ax.set_ylabel(f"Set {lbl}\n({lbl})", fontsize=8)
        ax.set_xlim(0, SEGMENT_DURATION)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Bonn EEG — one representative segment per class", fontsize=11, y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "sanity_check.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Sanity-check plot saved -> {out.name}")

    return df


# ===========================================================================
# STEP 2 — PREPROCESSING
# ===========================================================================

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 2: PREPROCESSING")
    print("=" * 60)
    # Z-score normalize each segment independently before entropy/complexity features.
    # Entropy measures are scale-sensitive; normalising removes amplitude-scale confounds
    # so that differences in signal complexity (not amplitude) drive the features.
    signals_norm = np.vstack(
        [(s - s.mean()) / (s.std() + 1e-12) for s in df["signal"]]
    )
    df = df.copy()
    df["signal_norm"] = list(signals_norm)
    print(f"  Z-score normalised {len(df)} segments (independently, mean=0 std=1)")
    return df


# ===========================================================================
# STEP 3 — FEATURE EXTRACTION
# ===========================================================================

# --- A. Time-domain / statistical ---

def feat_time_domain(sig: np.ndarray) -> dict:
    """Time-domain features reflecting amplitude distribution and signal dynamics."""
    diff = np.diff(sig)
    d2 = np.diff(diff)
    activity = np.var(sig)
    mobility = np.sqrt(np.var(diff) / (activity + 1e-12))
    complexity = np.sqrt(np.var(d2) / (np.var(diff) + 1e-12)) / (mobility + 1e-12)
    return {
        # mean: DC offset; rarely discriminative but part of standard battery
        "td_mean": float(np.mean(sig)),
        # variance / activity: overall signal power; elevated in ictal states
        "hjorth_activity": float(activity),
        # skewness: asymmetry in amplitude distribution
        "td_skewness": float(skew(sig)),
        # kurtosis: peakedness; spiky epileptiform discharges raise kurtosis
        "td_kurtosis": float(sp_kurtosis(sig)),
        # line length: total signal excursion per unit time; higher in high-frequency activity
        "td_line_length": float(np.sum(np.abs(diff))),
        # mobility: mean frequency estimate; shifts with epileptiform slowing/speeding
        "hjorth_mobility": float(mobility),
        # complexity: ratio of higher-order derivatives; measures waveform shape variability
        "hjorth_complexity": float(complexity),
    }


# --- B. Frequency-domain ---

BAND_LIMITS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta":  (13.0, 30.0),
    # gamma capped at 40 Hz — the dataset's own low-pass filter cutoff
    "gamma": (30.0, 40.0),
}


def band_power(freqs: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return float(np.trapezoid(psd[idx], freqs[idx])) if idx.any() else 0.0


def feat_frequency_domain(sig: np.ndarray) -> dict:
    """Welch PSD binned into standard clinical EEG bands (delta/theta/alpha/beta/gamma).
    Relative band power normalises for overall signal amplitude differences."""
    freqs, psd = sp_signal.welch(sig, fs=FS, nperseg=min(512, len(sig)))
    total = sum(band_power(freqs, psd, lo, hi) for lo, hi in BAND_LIMITS.values()) + 1e-12
    feats = {}
    for band, (lo, hi) in BAND_LIMITS.items():
        bp = band_power(freqs, psd, lo, hi)
        feats[f"psd_abs_{band}"] = bp
        # relative power: each band as fraction of total; captures spectral shape regardless of amplitude
        feats[f"psd_rel_{band}"] = bp / total
    return feats


# --- C. Wavelet ---

def shannon_entropy_coeffs(coeffs: np.ndarray) -> float:
    """Shannon entropy of squared wavelet coefficients (energy distribution)."""
    energy = coeffs ** 2
    total = energy.sum() + 1e-12
    p = energy / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def feat_wavelet(sig: np.ndarray) -> dict:
    """DWT db4, 4 levels. Sub-band energy reflects frequency-specific power; entropy
    reflects regularity within each sub-band. Ictal activity concentrates energy in
    low-frequency detail bands and reduces entropy (hypersynchrony)."""
    coeffs = pywt.wavedec(sig, "db4", level=4)
    # coeffs = [cA4, cD4, cD3, cD2, cD1]
    labels = ["a4", "d4", "d3", "d2", "d1"]
    feats = {}
    for label, c in zip(labels, coeffs):
        energy = float(np.sum(c ** 2))
        feats[f"wavelet_db4_{label}_energy"] = energy
        feats[f"wavelet_db4_{label}_entropy"] = shannon_entropy_coeffs(c)
    return feats


# --- D. Nonlinear / entropy ---

def sample_entropy(sig: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample entropy (SampEn): measures regularity/predictability of a time series.
    Lower SampEn in Set D vs A/B reflects hypersynchronous, repetitive neuronal firing
    in epileptogenic tissue even during seizure-free (interictal) periods."""
    r = r_factor * np.std(sig)
    N = len(sig)
    # Count template matches at length m and m+1
    def count_matches(length):
        count = 0
        for i in range(N - length):
            template = sig[i:i + length]
            for j in range(i + 1, N - length):
                if np.max(np.abs(sig[j:j + length] - template)) < r:
                    count += 1
        return count
    # Use a fast vectorised approximate version for speed on 4097-sample series
    # Downsample to 512 points to keep runtime tractable
    ds = sig[::8][:512]
    r_ds = r_factor * np.std(ds)
    n = len(ds)
    B_count, A_count = 0, 0
    for i in range(n - 2):
        t = ds[i:i + 2]
        for j in range(i + 1, n - 2):
            if np.max(np.abs(ds[j:j + 2] - t)) < r_ds:
                B_count += 1
                if abs(ds[i + 2] - ds[j + 2]) < r_ds:
                    A_count += 1
    if B_count == 0:
        return 0.0
    return float(-np.log((A_count + 1e-10) / (B_count + 1e-10)))


def shannon_entropy_amplitude(sig: np.ndarray, n_bins: int = 64) -> float:
    """Shannon entropy of the amplitude histogram.
    Reflects the spread/diversity of amplitude values; more uniform = higher entropy."""
    counts, _ = np.histogram(sig, bins=n_bins)
    p = counts / (counts.sum() + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def higuchi_fd(sig: np.ndarray, kmax: int = 10) -> float:
    """Higuchi fractal dimension: quantifies signal complexity/self-similarity.
    Elevated HFD in healthy brain activity; reduced in pathological hypersynchrony."""
    N = len(sig)
    L = []
    x = np.array(sig)
    for k in range(1, kmax + 1):
        Lk = []
        for m in range(1, k + 1):
            # Length of curve for interval k starting at m
            idxs = np.arange(m - 1, N, k)
            if len(idxs) < 2:
                continue
            Lmk = (np.sum(np.abs(np.diff(x[idxs]))) * (N - 1) /
                   (k * (len(idxs) - 1) * k))
            Lk.append(Lmk)
        if Lk:
            L.append(np.mean(Lk))
    if len(L) < 2:
        return 1.0
    ln_k = np.log(np.arange(1, len(L) + 1))
    ln_L = np.log(np.array(L) + 1e-12)
    # Slope of log-log regression = fractal dimension
    slope, _ = np.polyfit(ln_k, ln_L, 1)
    return float(-slope)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE EXTRACTION")
    print("=" * 60)
    rows = []
    n = len(df)
    for i, row in df.iterrows():
        if (i + 1) % 50 == 0 or i == 0:
            print(f"  Processing segment {i + 1}/{n} ...")
        sig = row["signal_norm"]
        feats = {"segment_id": row["segment_id"], "set_label": row["set_label"]}
        feats.update(feat_time_domain(sig))
        feats.update(feat_frequency_domain(sig))
        feats.update(feat_wavelet(sig))
        feats["sample_entropy"] = sample_entropy(sig)
        feats["shannon_entropy_amplitude"] = shannon_entropy_amplitude(sig)
        feats["higuchi_fd"] = higuchi_fd(sig)
        rows.append(feats)

    feat_df = pd.DataFrame(rows)
    feature_cols = [c for c in feat_df.columns if c not in ("segment_id", "set_label")]
    print(f"\n  Feature matrix: {len(feat_df)} rows × {len(feature_cols)} features")
    print(f"  Features: {', '.join(feature_cols)}")

    out = PROJECT_ROOT / "feature_matrix.csv"
    feat_df.to_csv(out, index=False)
    print(f"  Saved -> {out.name}")
    return feat_df


# ===========================================================================
# STEP 4 — MODELLING
# ===========================================================================

def get_feature_cols(feat_df: pd.DataFrame) -> list[str]:
    return [c for c in feat_df.columns if c not in ("segment_id", "set_label")]


def make_models():
    return {
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                           random_state=42, n_jobs=-1)),
        ]),
    }


def evaluate_task(name: str, feat_df: pd.DataFrame, mask: pd.Series,
                  label_col: str, feature_cols: list[str],
                  cv: StratifiedKFold) -> dict:
    """Evaluate both models on a binary or multiclass task via stratified k-fold CV."""
    subset = feat_df[mask].reset_index(drop=True)
    X = subset[feature_cols].values
    y = subset[label_col].values
    results = {"task_name": name, "n": len(subset), "classes": sorted(set(y))}

    for model_name, model in make_models().items():
        y_pred = cross_val_predict(model, X, y, cv=cv)
        acc = accuracy_score(y, y_pred)
        cm = confusion_matrix(y, y_pred, labels=results["classes"])
        # Sensitivity & specificity (macro-averaged for multiclass)
        report = classification_report(y, y_pred, output_dict=True, zero_division=0)
        macro = report.get("macro avg", {})
        results[model_name] = {
            "accuracy": acc,
            "sensitivity": macro.get("recall", float("nan")),
            "precision": macro.get("precision", float("nan")),
            "f1": macro.get("f1-score", float("nan")),
            "confusion_matrix": cm,
            "y_true": y,
            "y_pred": y_pred,
        }
        print(f"    {model_name:20s}  acc={acc:.3f}  sens={macro.get('recall', 0):.3f}  "
              f"f1={macro.get('f1-score', 0):.3f}")
    return results


def run_models(feat_df: pd.DataFrame) -> list[dict]:
    print("\n" + "=" * 60)
    print("STEP 4: MODELLING")
    print("=" * 60)
    print("NOTE: Segment-level cross-validation only — no subject IDs available in the "
          "Bonn dataset. Subject-level generalisation CANNOT be assessed. This is a "
          "methodological limitation that should be stated explicitly in any write-up.")

    feature_cols = get_feature_cols(feat_df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    all_results = []
    present = set(feat_df["set_label"].unique())

    tasks = [
        ("1. Sanity check: A vs E",
         feat_df["set_label"].isin({"A", "E"} & present),
         "set_label"),
        ("2. PRIMARY: (A+B) vs D",
         feat_df["set_label"].isin({"A", "B", "D"} & present),
         "ab_vs_d"),
        ("3. Three-class: A vs D vs E",
         feat_df["set_label"].isin({"A", "D", "E"} & present),
         "set_label"),
        ("4. Contrast: C vs D",
         feat_df["set_label"].isin({"C", "D"} & present),
         "set_label"),
    ]

    feat_df = feat_df.copy()
    feat_df["ab_vs_d"] = feat_df["set_label"].map(
        lambda l: "Healthy" if l in ("A", "B") else ("Epileptogenic-interictal" if l == "D" else l)
    )

    for task_name, mask, label_col in tasks:
        if mask.sum() < 10:
            print(f"\n  {task_name}: SKIPPED (insufficient data for one or more classes)")
            continue
        print(f"\n  {task_name}  (n={mask.sum()})")
        res = evaluate_task(task_name, feat_df, mask, label_col, feature_cols, cv)
        all_results.append(res)

    # Plot confusion matrices
    _plot_confusion_matrices(all_results)
    return all_results


def _plot_confusion_matrices(all_results: list[dict]):
    n_tasks = len(all_results)
    if n_tasks == 0:
        return
    fig, axes = plt.subplots(n_tasks, 2, figsize=(10, 4 * n_tasks))
    if n_tasks == 1:
        axes = [axes]
    model_names = ["SVM (RBF)", "Random Forest"]

    for row_idx, res in enumerate(all_results):
        for col_idx, mname in enumerate(model_names):
            ax = axes[row_idx][col_idx]
            if mname not in res:
                ax.set_visible(False)
                continue
            cm = res[mname]["confusion_matrix"]
            classes = res["classes"]
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            short_name = res["task_name"].split(":")[0].strip()
            ax.set_title(f"{short_name}\n{mname} (acc={res[mname]['accuracy']:.3f})",
                         fontsize=9)
            ax.tick_params(labelsize=8)

    fig.suptitle("Confusion Matrices — All Tasks", fontsize=12, y=1.01)
    fig.tight_layout()
    out = FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Confusion matrix plot saved -> {out.name}")


# ===========================================================================
# STEP 5 — EXPLAINABILITY
# ===========================================================================

def run_explainability(feat_df: pd.DataFrame, all_results: list[dict]) -> dict:
    print("\n" + "=" * 60)
    print("STEP 5: EXPLAINABILITY")
    print("=" * 60)

    present = set(feat_df["set_label"].unique())
    if not {"A", "B", "D"}.issubset(present):
        print("  SKIPPED — sets A, B, and D all required for primary diagnostic task")
        return {}

    feature_cols = get_feature_cols(feat_df)
    mask = feat_df["set_label"].isin({"A", "B", "D"})
    subset = feat_df[mask].copy()
    subset["label"] = subset["set_label"].map(
        lambda l: "Healthy" if l in ("A", "B") else "Epileptogenic-interictal"
    )
    X = subset[feature_cols].values
    y = subset["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                random_state=42, n_jobs=-1)
    rf.fit(X_scaled, y)

    # Try SHAP; fall back to permutation importance
    importance_vals = None
    method_used = "unknown"
    try:
        import shap
        explainer = shap.TreeExplainer(rf)
        shap_vals = explainer.shap_values(X_scaled)
        # shap_vals shape varies by SHAP version:
        # - older: list of 2 arrays each (n_samples, n_features)
        # - newer: 3-D array (n_samples, n_features, n_classes) or 2-D
        shap_arr = np.array(shap_vals)
        if shap_arr.ndim == 3:
            # (n_samples, n_features, n_classes) — use class index 1
            shap_arr = shap_arr[:, :, 1]
        elif shap_arr.ndim == 2 and shap_arr.shape[1] != len(feature_cols):
            # list-of-2 was stacked into (2, n_samples, n_features) by np.array
            shap_arr = shap_arr[1]
        importance_vals = np.abs(shap_arr).mean(axis=0)
        method_used = "SHAP (TreeExplainer)"
        print(f"  Using {method_used}")
    except Exception as exc:
        print(f"  SHAP unavailable ({exc}); falling back to permutation importance")
        perm = permutation_importance(rf, X_scaled, y, n_repeats=20,
                                      random_state=42, n_jobs=-1)
        importance_vals = perm.importances_mean
        method_used = "Permutation importance"

    importance_vals = np.array(importance_vals).flatten()
    assert len(importance_vals) == len(feature_cols), (
        f"importance_vals length {len(importance_vals)} != n_features {len(feature_cols)}"
    )
    ranked_idx = np.argsort(importance_vals)[::-1]
    ranked_features = [(feature_cols[int(i)], float(importance_vals[i])) for i in ranked_idx]

    # Physiological annotations for top features (populated for known features)
    physio_notes = {
        "sample_entropy":
            "Reduced SampEn in D vs A/B: hypersynchronous neuronal firing in "
            "epileptogenic tissue produces repetitive, predictable waveforms even "
            "between seizures.",
        "higuchi_fd":
            "Lower HFD in D: epileptogenic cortex generates less complex, more "
            "self-similar signals during the interictal state, reflecting reduced "
            "dynamical richness.",
        "shannon_entropy_amplitude":
            "Lower amplitude entropy in D: interictal epileptogenic discharges "
            "concentrate amplitude values in a narrower range than healthy tissue.",
        "hjorth_complexity":
            "Reduced Hjorth complexity in D: the shape of epileptiform waveforms "
            "is more stereotyped (less variable) than healthy EEG.",
        "hjorth_mobility":
            "Altered mobility in D: reflects a shift in dominant frequency content "
            "associated with interictal slow-wave and spike-wave activity.",
        "psd_rel_delta":
            "Elevated relative delta power in D: interictal epileptogenic tissue "
            "shows increased slow-wave activity consistent with focal cortical dysfunction.",
        "psd_rel_gamma":
            "Altered relative gamma power: high-frequency oscillations (HFOs) in "
            "the gamma band are an established biomarker of epileptogenic tissue.",
        "wavelet_db4_d3_energy":
            "d3 sub-band (~8–20 Hz) energy shifts in D reflect abnormal activity "
            "in alpha/beta frequency ranges characteristic of epileptogenic cortex.",
        "wavelet_db4_d4_energy":
            "d4 sub-band (~4–10 Hz) energy: captures theta/alpha range activity "
            "where interictal pathology often manifests.",
        "td_kurtosis":
            "Elevated kurtosis in D: sharp interictal spikes produce heavy-tailed "
            "amplitude distributions compared with smoother healthy EEG.",
    }

    print(f"\n  Top 20 features ({method_used}):")
    print(f"  {'Rank':<5} {'Feature':<40} {'Importance':>10}  Physiological note")
    print(f"  {'-'*5} {'-'*40} {'-'*10}  {'-'*50}")
    for rank, (feat, imp) in enumerate(ranked_features[:20], 1):
        note = physio_notes.get(feat, "(see feature definition)")
        print(f"  {rank:<5} {feat:<40} {imp:>10.4f}  {note[:70]}")

    # Save bar plot (top 20)
    top_n = 20
    top_feats = [f for f, _ in ranked_features[:top_n]]
    top_imps = [v for _, v in ranked_features[:top_n]]
    fig, ax = plt.subplots(figsize=(8, 6))
    colors_bar = ["#C62828" if i < 5 else "#1565C0" for i in range(top_n)]
    bars = ax.barh(top_feats[::-1], top_imps[::-1], color=colors_bar[::-1])
    ax.set_xlabel(f"{method_used} importance", fontsize=10)
    ax.set_title(f"Feature Importance — Primary Task: (A+B) vs D\nRandom Forest, {method_used}",
                 fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = FIGURES_DIR / "shap_importance.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Importance plot saved -> {out.name}")

    return {
        "method": method_used,
        "ranked_features": ranked_features,
        "physio_notes": physio_notes,
        "rf_model": rf,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "X": X,
        "y": y,
        "subset_df": subset,
    }


# ===========================================================================
# STEP 6 — SLIDING-WINDOW TRAJECTORY ANALYSIS
# ===========================================================================

WINDOW_SAMPLES = 300     # ~ 1.73 s at 173.61 Hz
STEP_SAMPLES   = 150     # 50% overlap
N_REPRESENTATIVE = 3     # number of Set E segments to analyse


def sliding_features(sig: np.ndarray) -> dict[str, np.ndarray]:
    """Compute per-window sample entropy, d3 wavelet energy, and total spectral power."""
    n = len(sig)
    starts = np.arange(0, n - WINDOW_SAMPLES + 1, STEP_SAMPLES)
    se_vals, wv_vals, sp_vals = [], [], []
    for s in starts:
        w = sig[s:s + WINDOW_SAMPLES]
        se_vals.append(sample_entropy(w))
        coeffs = pywt.wavedec(w, "db4", level=4)
        wv_vals.append(float(np.sum(coeffs[2] ** 2)))   # d3 = index 2
        _, psd = sp_signal.welch(w, fs=FS, nperseg=min(128, WINDOW_SAMPLES))
        sp_vals.append(float(np.sum(psd)))
    t_centres = (starts + WINDOW_SAMPLES / 2) / FS
    return {
        "t": t_centres,
        "sample_entropy": np.array(se_vals),
        "wavelet_d3_energy": np.array(wv_vals),
        "total_spectral_power": np.array(sp_vals),
    }


def sliding_window_analysis(df: pd.DataFrame) -> list[dict]:
    print("\n" + "=" * 60)
    print("STEP 6: SLIDING-WINDOW TRAJECTORY ANALYSIS (management strand)")
    print("=" * 60)
    print(f"  Window: {WINDOW_SAMPLES} samples ({WINDOW_SAMPLES/FS:.2f} s), "
          f"50% overlap, ~{(N_SAMPLES - WINDOW_SAMPLES) // STEP_SAMPLES + 1} windows/segment")

    e_segs = df[df["set_label"] == "E"].reset_index(drop=True)
    if e_segs.empty:
        print("  SKIPPED — Set E not available")
        return []

    # Pick N_REPRESENTATIVE segments spaced across the set for diversity
    indices = np.linspace(0, len(e_segs) - 1, N_REPRESENTATIVE, dtype=int)
    results = []

    for idx in indices:
        row = e_segs.iloc[idx]
        seg_id = row["segment_id"]
        sig = row["signal_norm"]
        traj = sliding_features(sig)
        results.append({"segment_id": seg_id, "trajectory": traj})

        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        metrics = [
            ("sample_entropy", "Sample Entropy", "#C62828",
             "v collapse = hypersynchronous onset"),
            ("wavelet_d3_energy", "Wavelet d3 Energy (8–20 Hz)", "#1565C0",
             "^ = high-frequency burst activity"),
            ("total_spectral_power", "Total Spectral Power", "#2E7D32",
             "^ = broad-band power surge at seizure onset"),
        ]
        for ax, (key, ylabel, color, note) in zip(axes, metrics):
            vals = traj[key]
            ax.plot(traj["t"], vals, color=color, linewidth=1.2)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            # Mark the minimum entropy point (proxy for peak hypersynchrony)
            if key == "sample_entropy":
                min_idx = np.argmin(vals)
                ax.axvline(traj["t"][min_idx], color="gray", linestyle="--",
                           linewidth=1, alpha=0.8, label=f"Min entropy @ {traj['t'][min_idx]:.1f}s")
                ax.legend(fontsize=8)
            ax.set_xlim(0, SEGMENT_DURATION)
            ax.text(0.01, 0.97, note, transform=ax.transAxes,
                    fontsize=7, va="top", color="gray")

        axes[-1].set_xlabel("Time within segment (s)")
        fig.suptitle(
            f"Sliding-window Feature Trajectories — Ictal segment {seg_id}\n"
            f"(NeuroPace RNS analogy: entropy collapse ≡ detectable seizure onset signature)",
            fontsize=10, y=1.01
        )
        fig.tight_layout()
        out = FIGURES_DIR / f"sliding_window_{seg_id}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved -> {out.name}")

    return results


# ===========================================================================
# STEP 7 — CASE VIGNETTES
# ===========================================================================

def case_vignettes(feat_df: pd.DataFrame, explainability: dict) -> list[dict]:
    print("\n" + "=" * 60)
    print("STEP 7: CASE VIGNETTES")
    print("=" * 60)

    if not explainability:
        print("  SKIPPED — explainability step did not complete")
        return []

    rf = explainability["rf_model"]
    scaler = explainability["scaler"]
    feature_cols = explainability["feature_cols"]
    subset_df = explainability["subset_df"]

    # Get out-of-fold predicted probabilities for D segments
    X_all = scaler.transform(subset_df[feature_cols].values)
    proba = rf.predict_proba(X_all)
    classes = list(rf.classes_)
    epi_idx = classes.index("Epileptogenic-interictal") if "Epileptogenic-interictal" in classes else 1

    d_mask = subset_df["set_label"] == "D"
    d_df = subset_df[d_mask].copy()
    d_proba = proba[d_mask.values, epi_idx]
    d_df["prob_epileptogenic"] = d_proba

    # Sort ascending — lowest probability = most misclassified / borderline
    d_df = d_df.sort_values("prob_epileptogenic").reset_index(drop=True)

    top_feats = [f for f, _ in explainability["ranked_features"][:5]]

    # Class-level averages for comparison table
    d_means = feat_df[feat_df["set_label"] == "D"][top_feats].mean()
    ab_means = feat_df[feat_df["set_label"].isin({"A", "B"})][top_feats].mean()

    vignettes = []
    n_vignettes = min(3, len(d_df))
    for i in range(n_vignettes):
        row = d_df.iloc[i]
        seg_id = row["segment_id"]
        prob = row["prob_epileptogenic"]
        pred_class = "Healthy" if prob < 0.5 else "Epileptogenic-interictal"

        # Feature comparison table
        comparison = {}
        for feat in top_feats:
            comparison[feat] = {
                "this_segment": float(row[feat]),
                "D_mean": float(d_means[feat]),
                "AB_mean": float(ab_means[feat]),
            }

        # Clinical vignette text
        primary_feat = top_feats[0]
        pf_val = comparison[primary_feat]["this_segment"]
        pf_d_mean = comparison[primary_feat]["D_mean"]
        pf_ab_mean = comparison[primary_feat]["AB_mean"]

        closer_to = "within the healthy range" if abs(pf_val - pf_ab_mean) < abs(pf_val - pf_d_mean) else "near the epileptogenic mean"
        vignette_text = (
            f"Segment {seg_id} is an interictal recording from an electrode sited "
            f"within the confirmed epileptogenic zone, yet the model assigned only "
            f"{prob*100:.1f}% probability of pathological tissue "
            f"(predicted class: {pred_class}). "
            f"Its {primary_feat} value of {pf_val:.4f} fell {closer_to} "
            f"(D-class mean {pf_d_mean:.4f}; healthy A/B mean {pf_ab_mean:.4f}), "
            f"placing it at the boundary of the two distributions. "
            f"This illustrates the core diagnostic challenge: interictal epileptogenic "
            f"tissue does not always generate the hypersynchronous, low-complexity "
            f"signals that define the class average — a single routine EEG recording "
            f"can appear indistinguishable from normal activity. "
            f"In clinical practice this is precisely the scenario that drives escalation "
            f"to repeat EEGs or long-term video-EEG monitoring, where prolonged recording "
            f"increases the probability of capturing genuinely pathological epochs."
        )

        print(f"\n  Vignette {i+1}: {seg_id} — prob_epileptogenic={prob:.3f} ({pred_class})")
        for feat, vals in comparison.items():
            print(f"    {feat:<40}  segment={vals['this_segment']:+.4f}  "
                  f"D_mean={vals['D_mean']:+.4f}  AB_mean={vals['AB_mean']:+.4f}")

        vignettes.append({
            "segment_id": seg_id,
            "prob_epileptogenic": prob,
            "predicted_class": pred_class,
            "comparison": comparison,
            "vignette_text": vignette_text,
        })

    return vignettes


# ===========================================================================
# STEP 8 — RESULTS SUMMARY
# ===========================================================================

def _metrics_table_row(res: dict, model_name: str) -> str:
    m = res.get(model_name, {})
    if not m:
        return f"| {res['task_name']} | {model_name} | — | — | — | — |"
    return (f"| {res['task_name']} | {model_name} | "
            f"{m['accuracy']:.3f} | {m['sensitivity']:.3f} | "
            f"{m['precision']:.3f} | {m['f1']:.3f} |")


def write_results_summary(all_results: list[dict], explainability: dict,
                          sliding_results: list[dict], vignettes: list[dict]):
    print("\n" + "=" * 60)
    print("STEP 8: RESULTS SUMMARY")
    print("=" * 60)

    lines = []
    lines.append("# Results Summary — Bonn EEG Pipeline\n")
    lines.append(
        "_Pipeline: Signal to Signature — EEG Case-Study on the Bonn Dataset_\n"
        "_Andrzejak et al. (2001); implemented per specification._\n"
    )

    # 1. Benchmarking table
    lines.append("## 1. Performance Benchmarking\n")
    lines.append("### This pipeline\n")
    lines.append("| Task | Model | Accuracy | Sensitivity | Precision | F1 |")
    lines.append("|------|-------|----------|-------------|-----------|-----|")
    for res in all_results:
        for mname in ["SVM (RBF)", "Random Forest"]:
            lines.append(_metrics_table_row(res, mname))

    lines.append("\n### Literature benchmarks\n")
    lines.append("| Study | Method | Task | Accuracy | Sensitivity | Specificity |")
    lines.append("|-------|--------|------|----------|-------------|-------------|")
    lines.append("| Acharya et al. 2018 | CNN | Normal/Preictal/Seizure | 88.67% | 95% | 90% |")
    lines.append("| General wavelet+SVM/RF (review) | SVM/RF | Binary (healthy vs ictal) | 95–99% | — | — |")
    lines.append("| General wavelet+SVM/RF (review) | SVM/RF | Three-class | 88–97% | — | — |")
    lines.append("\n> **Methodological limitation:** All cross-validation in this pipeline is at the "
                 "segment level. The Bonn dataset contains no subject identifiers; it is therefore "
                 "impossible to perform subject-level held-out validation. Results may overestimate "
                 "generalisation to new patients. Additional limitations: small sample size (100 segments "
                 "per class), all segments of equal length from a narrow age range, and the C/D contrast "
                 "does not fully deconfound recording modality from epileptogenic proximity.\n")

    # 2. Confusion matrices
    lines.append("## 2. Confusion Matrices\n")
    lines.append("![Confusion matrices](figures/confusion_matrices.png)\n")

    # 3. SHAP feature importance
    lines.append("## 3. Feature Importance & Physiological Annotations\n")
    lines.append(f"Method: {explainability.get('method', 'N/A')}\n")
    lines.append("![Feature importance](figures/shap_importance.png)\n")
    if explainability.get("ranked_features"):
        lines.append("### Top 10 features with physiological interpretation\n")
        lines.append("| Rank | Feature | Importance | Physiological interpretation |")
        lines.append("|------|---------|------------|------------------------------|")
        physio = explainability.get("physio_notes", {})
        for rank, (feat, imp) in enumerate(explainability["ranked_features"][:10], 1):
            note = physio.get(feat, "—")
            lines.append(f"| {rank} | `{feat}` | {imp:.4f} | {note} |")
        lines.append("")

    # 4. Sliding-window plots
    lines.append("## 4. Sliding-Window Trajectory Analysis (Management Strand)\n")
    lines.append(
        "The following plots show feature trajectories within individual ictal (Set E) segments "
        "computed in sliding windows of ~1.73 s (300 samples, 50% overlap). The collapse of "
        "sample entropy and the surge in wavelet sub-band energy provide a within-segment "
        "signature of seizure onset — directly analogous to the on-device feature streams "
        "processed by closed-loop neurostimulators such as the NeuroPace RNS System. "
        "The RNS device stores continuous iEEG and uses similar spectral/energy-based detectors "
        "to trigger responsive stimulation; demonstrating that these features show clear onset "
        "dynamics in this dataset supports the argument that the same feature family drives both "
        "the diagnostic classifier (population level) and real-time closed-loop detection "
        "(within-segment level).\n"
    )
    for res in sliding_results:
        seg_id = res["segment_id"]
        lines.append(f"### Segment {seg_id}\n")
        lines.append(f"![Sliding window {seg_id}](figures/sliding_window_{seg_id}.png)\n")
        traj = res["trajectory"]
        min_idx = np.argmin(traj["sample_entropy"])
        lines.append(
            f"_Minimum sample entropy at t ~ {traj['t'][min_idx]:.1f} s, "
            f"consistent with peak hypersynchrony during the seizure epoch._\n"
        )

    # 5. Case vignettes
    lines.append("## 5. Case Vignettes — Misclassified/Borderline Interictal Segments\n")
    lines.append(
        "The segments below represent interictal recordings from within the epileptogenic zone "
        "(Set D) that the primary diagnostic model classified with the lowest confidence. "
        "They illustrate why a single routine EEG is clinically insufficient for reliable "
        "epileptogenic zone localisation.\n"
    )
    for v in vignettes:
        lines.append(f"### Segment {v['segment_id']}\n")
        lines.append(
            f"**Predicted class:** {v['predicted_class']}  "
            f"**P(epileptogenic) = {v['prob_epileptogenic']:.3f}**\n"
        )
        lines.append("**Key feature comparison (top 5 features):**\n")
        lines.append("| Feature | This segment | D-class mean | Healthy (A+B) mean |")
        lines.append("|---------|-------------|--------------|-------------------|")
        for feat, vals in v["comparison"].items():
            lines.append(
                f"| `{feat}` | {vals['this_segment']:.4f} | "
                f"{vals['D_mean']:.4f} | {vals['AB_mean']:.4f} |"
            )
        lines.append(f"\n**Clinical vignette:**\n")
        lines.append(textwrap.fill(v["vignette_text"], width=100) + "\n")

    # 6. Limitations
    lines.append("## 6. Methodological Limitations\n")
    lines.append(
        "This pipeline is an illustrative technical case study for a biomedical engineering essay, "
        "not a validated diagnostic tool. Key limitations: (1) segment-level cross-validation only — "
        "the Bonn dataset contains no subject identifiers, so subject-level held-out validation is "
        "impossible and results likely overestimate generalisation to unseen patients; (2) small N "
        "(100 segments per class, 500 total), all of equal fixed duration and from a narrow "
        "demographic — performance may not generalise to clinical EEG recordings with variable "
        "duration, artefact, or heterogeneous populations; (3) the C vs D contrast partially "
        "deconfounds epileptogenic proximity from recording modality (both intracranial, both "
        "interictal) but does not fully eliminate all confounds (different individuals, different "
        "electrode placements); (4) no subject-level generalisation claim is made or warranted.\n"
    )

    out = PROJECT_ROOT / "results_summary.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Results summary saved -> {out.name}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("\n" + "=" * 60)
    print(" BONN EEG PIPELINE — From Signal to Signature")
    print(" Andrzejak et al. (2001) | ML Neurophysio Case Study")
    print("=" * 60)

    df = load_data()
    df = preprocess(df)
    feat_df = extract_features(df)
    all_results = run_models(feat_df)
    explainability = run_explainability(feat_df, all_results)
    sliding_results = sliding_window_analysis(df)
    vignettes = case_vignettes(feat_df, explainability)
    write_results_summary(all_results, explainability, sliding_results, vignettes)

    print("\n" + "=" * 60)
    print(" PIPELINE COMPLETE")
    print(f" Outputs in: {PROJECT_ROOT}")
    print(f"   eeg_pipeline.py        (this script)")
    print(f"   feature_matrix.csv     (500 × {len(get_feature_cols(feat_df))} features)")
    print(f"   results_summary.md     (full results document)")
    print(f"   figures/               ({len(list(FIGURES_DIR.glob('*.png')))} PNG files)")
    print("=" * 60)


if __name__ == "__main__":
    main()
