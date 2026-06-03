"""
╔══════════════════════════════════════════════════════════════════════╗
║         SmartMill Uganda — Signal Analysis & ML Simulation           ║
║         Progress Presentation Demo  |  April 2025                    ║
║                                                                       ║
║  PURPOSE: Demonstrate the complete signal processing and anomaly     ║
║  detection pipeline that underpins the SmartMill IoT system.         ║
║                                                                       ║
║  USAGE: Run this script, then use the menu to explore each fault     ║
║  type interactively. All figures are saved automatically.            ║
║                                                                       ║
║  REQUIREMENTS: pip install numpy matplotlib scikit-learn scipy       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis as sp_kurtosis, skew as sp_skew
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings("ignore")

# ── Consistent style ────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "grid.linestyle":   "--",
    "figure.facecolor": "white",
    "axes.facecolor":   "#FAFAFA",
})

COLORS = {
    "normal":    "#1D9E75",
    "imbalance": "#378ADD",
    "misalign":  "#EF9F27",
    "bearing":   "#E24B4A",
    "overload":  "#7F77DD",
    "belt":      "#D4537E",
}

FAULT_LABELS  = ["Normal", "Imbalance", "Misalignment", "Bearing Wear", "Overload"]
FAULT_KEYS    = ["normal", "imbalance", "misalign", "bearing", "overload"]

# ═══════════════════════════════════════════════════════════════════════
#  SIGNAL GENERATION
# ═══════════════════════════════════════════════════════════════════════

SAMPLE_RATE = 1000          # Hz  — ESP32 MPU6050 @ 1kHz
WINDOW_SIZE = 512           # samples per analysis window
SHAFT_FREQ  = 25.0          # Hz  — 1500 RPM / 60

np.random.seed(42)

def _t(n=WINDOW_SIZE):
    """Time vector for one window."""
    return np.linspace(0, n / SAMPLE_RATE, n, endpoint=False)

def generate_signal(state: str, severity: float = 1.0) -> np.ndarray:
    """
    Generate a synthetic vibration signal for the given machine state.

    Each fault type is modelled on documented physical phenomena:
      - Imbalance   → dominant peak at 1× shaft speed (25 Hz)
      - Misalignment → dominant peaks at 1× and 2× shaft speed
      - Bearing wear → random impulses (kurtosis >> 3) + broadband noise
      - Overload    → elevated broadband + harmonics from loading
      - Belt fault  → amplitude modulation at belt-pass frequency (~6 Hz)

    severity: 1.0 = standard fault amplitude
    """
    t = _t()
    noise = np.random.randn(WINDOW_SIZE) * 0.08

    if state == "normal":
        sig = np.sin(2*np.pi*SHAFT_FREQ*t) * 0.35
        sig += np.sin(2*np.pi*50*t) * 0.05
        sig += noise

    elif state == "imbalance":
        amp = 0.35 + severity * 1.0
        sig = np.sin(2*np.pi*SHAFT_FREQ*t) * amp
        sig += np.sin(2*np.pi*(SHAFT_FREQ*2)*t) * 0.08
        sig += noise * 1.5

    elif state == "misalign":
        sig = np.sin(2*np.pi*SHAFT_FREQ*t) * 0.4
        sig += np.sin(2*np.pi*(SHAFT_FREQ*2)*t) * (0.3 + severity * 0.8)
        sig += np.sin(2*np.pi*(SHAFT_FREQ*3)*t) * 0.15
        sig += noise * 1.2

    elif state == "bearing":
        # Impulse train at bearing defect frequency (~110 Hz for typical inner race)
        defect_freq = 110.0
        carrier = np.sin(2*np.pi*SHAFT_FREQ*t) * 0.35
        # Random impulses — kurtosis signature
        impulses = np.zeros(WINDOW_SIZE)
        n_impacts = int(SAMPLE_RATE / defect_freq * WINDOW_SIZE / SAMPLE_RATE)
        impact_idx = np.random.choice(WINDOW_SIZE, n_impacts, replace=False)
        impulses[impact_idx] = severity * np.random.uniform(1.5, 3.5, n_impacts)
        sig = carrier + impulses * 0.6 + noise * 2.0

    elif state == "overload":
        # Multiple harmonics + elevated amplitude
        sig  = np.sin(2*np.pi*SHAFT_FREQ*t) * (0.4 + severity * 0.3)
        sig += np.sin(2*np.pi*(SHAFT_FREQ*2)*t) * 0.25
        sig += np.sin(2*np.pi*(SHAFT_FREQ*3)*t) * 0.18
        sig += np.sin(2*np.pi*(SHAFT_FREQ*4)*t) * 0.12
        sig += noise * 2.0

    elif state == "belt":
        belt_pass = 6.0   # belt-pass frequency ~6 Hz for typical setup
        modulation = 1 + severity * 0.6 * np.sin(2*np.pi*belt_pass*t)
        sig = np.sin(2*np.pi*SHAFT_FREQ*t) * 0.4 * modulation
        sig += noise * 1.5

    else:
        sig = noise

    # Convert to mm/s — scale so RMS in representative range
    return sig * 10.0


# ═══════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (mirrors ESP32 firmware feature vector)
# ═══════════════════════════════════════════════════════════════════════

def extract_features(signal: np.ndarray) -> dict:
    """
    Extract the 10-element feature vector computed on the ESP32 edge node.

    Time-domain  : RMS, peak, std, kurtosis, crest factor, skewness
    Frequency-domain: top-3 FFT peak amplitudes and their frequencies
    """
    n = len(signal)
    rms_val      = np.sqrt(np.mean(signal**2))
    peak_val     = np.max(np.abs(signal))
    std_val      = np.std(signal)
    kurt_val     = float(sp_kurtosis(signal, fisher=False))   # non-Fisher: normal ≈ 3
    crest_val    = peak_val / (rms_val + 1e-9)
    skew_val     = float(sp_skew(signal))

    # FFT magnitude spectrum (positive frequencies only)
    freqs     = fftfreq(n, d=1.0/SAMPLE_RATE)
    fft_mag   = np.abs(fft(signal))[:n//2]
    fft_freqs = freqs[:n//2]

    # Top-3 dominant frequency peaks (excluding DC bin 0)
    peak_indices  = np.argsort(fft_mag[1:])[::-1][:3] + 1
    top_freqs     = fft_freqs[peak_indices]
    top_amps      = fft_mag[peak_indices] / n

    return {
        "rms":          round(rms_val,  4),
        "peak":         round(peak_val, 4),
        "std":          round(std_val,  4),
        "kurtosis":     round(kurt_val, 4),
        "crest_factor": round(crest_val,4),
        "skewness":     round(skew_val, 4),
        "fft_freq_1":   round(float(top_freqs[0]), 2),
        "fft_amp_1":    round(float(top_amps[0]),  4),
        "fft_freq_2":   round(float(top_freqs[1]), 2),
        "fft_amp_2":    round(float(top_amps[1]),  4),
    }

def features_to_vector(feat: dict) -> np.ndarray:
    """Return ordered numpy array for ML model input."""
    return np.array([
        feat["rms"], feat["peak"], feat["std"], feat["kurtosis"],
        feat["crest_factor"], feat["skewness"],
        feat["fft_freq_1"], feat["fft_amp_1"],
        feat["fft_freq_2"], feat["fft_amp_2"],
    ])


# ═══════════════════════════════════════════════════════════════════════
#  DATASET GENERATION
# ═══════════════════════════════════════════════════════════════════════

def build_dataset(n_per_class: int = 200, severities: list = None):
    """
    Generate a balanced labeled dataset of feature vectors.
    n_per_class windows per fault type.
    Returns X (n×10), y (n,), y_labels (n,)
    """
    if severities is None:
        severities = [0.6, 1.0, 1.5]

    X, y, y_labels = [], [], []

    for class_idx, key in enumerate(FAULT_KEYS):
        for i in range(n_per_class):
            sev = np.random.choice(severities) if key != "normal" else 1.0
            sig  = generate_signal(key, severity=sev)
            feat = extract_features(sig)
            X.append(features_to_vector(feat))
            y.append(class_idx)
            y_labels.append(FAULT_LABELS[class_idx])

    return np.array(X), np.array(y), np.array(y_labels)


# ═══════════════════════════════════════════════════════════════════════
#  DEMO FUNCTIONS  — called by the interactive menu
# ═══════════════════════════════════════════════════════════════════════

def demo_single_fault(state: str, severity: float = 1.0):
    """
    Figure 1 — Waveform + FFT + Feature summary for one fault state.
    This is the slide you show when someone asks "what does X look like?"
    """
    sig  = generate_signal(state, severity)
    feat = extract_features(sig)
    t    = _t()

    # FFT
    n         = len(sig)
    freqs     = fftfreq(n, d=1.0/SAMPLE_RATE)[:n//2]
    fft_mag   = np.abs(fft(sig))[:n//2] / n

    color = COLORS.get(state, "#444")
    title = state.capitalize().replace("misalign", "Misalignment").replace("bearing", "Bearing Wear").replace("overload", "Motor Overload")

    fig = plt.figure(figsize=(14, 7), constrained_layout=True)
    fig.suptitle(f"SmartMill Uganda — Signal Analysis: {title}  (severity ×{severity:.1f})",
                 fontsize=14, fontweight="bold", y=1.02)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── Time domain ─────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(t * 1000, sig, color=color, lw=0.8, alpha=0.85)
    ax1.axhline(0, color="#999", lw=0.5)
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Acceleration (g)")
    ax1.set_title("Time-Domain Vibration Signal")
    ax1.set_xlim(0, t[-1]*1000)

    # ISO 10816 annotation bands on time-domain
    rms = feat["rms"]
    iso_color = "#1D9E75" if rms < 4 else ("#EF9F27" if rms < 7 else "#E24B4A")
    iso_label = "ISO Zone A — Normal" if rms < 4 else ("ISO Zone B — Caution" if rms < 7 else "ISO Zone C — Warning")
    ax1.text(0.99, 0.05, f"RMS = {rms:.2f} mm/s  |  {iso_label}",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=9,
             color="white", bbox=dict(boxstyle="round,pad=0.3", facecolor=iso_color, alpha=0.9))

    # ── Frequency domain ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.bar(freqs[1:120], fft_mag[1:120], width=1.0, color=color, alpha=0.75, label="FFT spectrum")

    # Mark shaft harmonics
    for harmonic in [1, 2, 3, 4]:
        hf = SHAFT_FREQ * harmonic
        if hf < freqs[119]:
            ax2.axvline(hf, color="#E24B4A", lw=1.0, ls="--", alpha=0.7)
            ax2.text(hf + 0.5, ax2.get_ylim()[1] * 0.85, f"{harmonic}×\n({hf:.0f}Hz)",
                     fontsize=8, color="#E24B4A", ha="left")

    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude (normalised)")
    ax2.set_title("Frequency-Domain Spectrum (FFT)")
    ax2.set_xlim(0, 200)

    # ── Feature card ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[:, 2])
    ax3.axis("off")

    feature_rows = [
        ("Feature",          "Value",     "Threshold",   "Status"),
        ("RMS (mm/s)",       f"{feat['rms']:.2f}",    "< 4.0",   "✓" if feat["rms"]<4 else "⚠"),
        ("Kurtosis",         f"{feat['kurtosis']:.2f}","< 4.0",  "✓" if feat["kurtosis"]<4 else "⚠"),
        ("Crest Factor",     f"{feat['crest_factor']:.2f}", "-",  "-"),
        ("Skewness",         f"{feat['skewness']:.2f}", "≈ 0",    "✓" if abs(feat["skewness"])<1 else "⚠"),
        ("Peak Freq 1 (Hz)", f"{feat['fft_freq_1']:.1f}", f"≈ {SHAFT_FREQ:.0f}Hz", "-"),
        ("FFT Amp 1",        f"{feat['fft_amp_1']:.4f}", "-",      "-"),
        ("Peak Freq 2 (Hz)", f"{feat['fft_freq_2']:.1f}", f"≈ {SHAFT_FREQ*2:.0f}Hz", "-"),
    ]

    row_colors = [["#D5E8F0","#D5E8F0","#D5E8F0","#D5E8F0"]]
    for i, row in enumerate(feature_rows[1:]):
        c = "#FAFAFA" if i % 2 == 0 else "#F3F3F3"
        row_colors.append([c, c, c, c])

    tbl = ax3.table(cellText=feature_rows[1:], colLabels=feature_rows[0],
                    loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.6)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#2E4057")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor(row_colors[row][col])
        cell.set_edgecolor("#CCCCCC")

    ax3.set_title("Feature Vector (ESP32 Edge Output)", fontsize=10, fontweight="bold", pad=8)

    fname = f"smartmill_signal_{state}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✓ Saved: {fname}")


def demo_all_faults_comparison():
    """
    Figure 2 — Side-by-side waveforms for all 5 fault types.
    Shows how each fault has a visually distinctive signature.
    """
    fig, axes = plt.subplots(len(FAULT_KEYS), 2, figsize=(14, 14), constrained_layout=True)
    fig.suptitle("SmartMill Uganda — Vibration Signatures Across All Fault Types\n"
                 "(Left: Time Domain  |  Right: Frequency Spectrum)",
                 fontsize=13, fontweight="bold")

    for i, (key, label) in enumerate(zip(FAULT_KEYS, FAULT_LABELS)):
        sig  = generate_signal(key, severity=1.0)
        feat = extract_features(sig)
        t    = _t()
        color = COLORS[key]

        n       = len(sig)
        freqs   = fftfreq(n, d=1.0/SAMPLE_RATE)[:n//2]
        fft_mag = np.abs(fft(sig))[:n//2] / n

        # Time domain
        ax_t = axes[i][0]
        ax_t.plot(t * 1000, sig, color=color, lw=0.7, alpha=0.9)
        ax_t.set_ylabel(label, fontsize=10, fontweight="bold")
        ax_t.set_xlim(0, t[-1]*1000)
        rms  = feat["rms"]
        kurt = feat["kurtosis"]
        ax_t.text(0.01, 0.88, f"RMS={rms:.2f}  Kurt={kurt:.1f}",
                  transform=ax_t.transAxes, fontsize=8.5, color="#333")
        if i == len(FAULT_KEYS) - 1:
            ax_t.set_xlabel("Time (ms)")

        # Frequency domain
        ax_f = axes[i][1]
        ax_f.bar(freqs[1:100], fft_mag[1:100], width=1.0, color=color, alpha=0.75)
        for h in [1, 2, 3]:
            hf = SHAFT_FREQ * h
            ax_f.axvline(hf, color="#E24B4A", lw=0.8, ls="--", alpha=0.5)
        ax_f.set_xlim(0, 180)
        if i == len(FAULT_KEYS) - 1:
            ax_f.set_xlabel("Frequency (Hz)")

    # Legend for shaft harmonics
    fig.text(0.72, 0.01, "  ─ ─  Shaft harmonics (1×, 2×, 3× = 25, 50, 75 Hz)",
             fontsize=9, color="#E24B4A", ha="left")

    plt.savefig("smartmill_all_faults.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  ✓ Saved: smartmill_all_faults.png")


def demo_isolation_forest():
    """
    Figure 3 — Train Isolation Forest on NORMAL data only, then score all states.
    Shows anomaly scores and detection capability. This is the core ML slide.
    """
    print("\n  Generating dataset …")
    N_NORMAL  = 300   # training samples (all normal)
    N_TEST    = 80    # test windows per class

    # Build training set — NORMAL ONLY (unsupervised)
    X_train = []
    for _ in range(N_NORMAL):
        sig  = generate_signal("normal", severity=1.0)
        X_train.append(features_to_vector(extract_features(sig)))
    X_train = np.array(X_train)

    print("  Training Isolation Forest on normal operation data …")
    clf = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    clf.fit(X_train)
    print("  Training complete.")

    # Calibrate threshold using training score distribution (5th percentile)
    # This is how the real system sets its alert threshold
    train_scores = clf.score_samples(X_train)
    threshold    = np.percentile(train_scores, 5)
    print(f"  Anomaly threshold (5th pct of training scores): {threshold:.4f}")

    # Score all fault types — use RAW scores (not normalised per class)
    scores_by_class = {}
    for key, label in zip(FAULT_KEYS, FAULT_LABELS):
        X_test = []
        for _ in range(N_TEST):
            sev = 1.2 if key != "normal" else 1.0
            sig  = generate_signal(key, severity=sev)
            X_test.append(features_to_vector(extract_features(sig)))
        X_test = np.array(X_test)
        raw_scores = clf.score_samples(X_test)
        # Convert to 0-1 anomaly score using global training min/max
        lo, hi = train_scores.min(), train_scores.max()
        normalised    = (raw_scores - lo) / (hi - lo + 1e-9)
        anomaly_score = np.clip(1.0 - normalised, 0, 1)
        scores_by_class[key] = (anomaly_score, label)
    # Threshold in normalised space
    threshold_norm = np.clip(1.0 - (threshold - train_scores.min()) /
                             (train_scores.max() - train_scores.min() + 1e-9), 0, 1)

    # ── Figure layout ────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    fig.suptitle("SmartMill Uganda — Isolation Forest Anomaly Detection\n"
                 "Trained exclusively on normal operation data (n=300 windows)",
                 fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(2, 3, figure=fig)

    # ── Box plot of anomaly scores by class ─────────────────────────
    ax_box = fig.add_subplot(gs[0, :])
    positions = np.arange(len(FAULT_KEYS))
    for i, key in enumerate(FAULT_KEYS):
        scores, label = scores_by_class[key]
        bp = ax_box.boxplot(scores, positions=[i], widths=0.5, patch_artist=True,
                            medianprops=dict(color="white", linewidth=2))
        for patch in bp["boxes"]:
            patch.set_facecolor(COLORS[key])
            patch.set_alpha(0.8)

    ax_box.axhline(threshold_norm, color="#E24B4A", lw=1.5, ls="--", label=f"Alert threshold ({threshold_norm:.2f})")
    ax_box.set_xticks(positions)
    ax_box.set_xticklabels(FAULT_LABELS, fontsize=11)
    ax_box.set_ylabel("Anomaly Score (0 = normal, 1 = fault)", fontsize=11)
    ax_box.set_title("Anomaly Score Distribution — Higher = More Anomalous", fontsize=11)
    ax_box.set_ylim(-0.05, 1.1)
    ax_box.legend(fontsize=10)

    # Add detection rate annotation
    for i, key in enumerate(FAULT_KEYS):
        scores, _ = scores_by_class[key]
        det_rate = (scores > threshold_norm).mean() * 100
        ax_box.text(i, 1.05, f"{det_rate:.0f}%\ndetected",
                    ha="center", fontsize=8.5, color=COLORS[key], fontweight="bold")

    # ── Score timeline for each fault class ─────────────────────────
    for i, key in enumerate(FAULT_KEYS):
        ax = fig.add_subplot(gs[1, i % 3]) if i < 3 else None
        # Only plot first 3 fault classes in bottom row (space limited)

    # Use a single combined timeline instead
    ax_time = fig.add_subplot(gs[1, :])
    start = 0
    for key, label in zip(FAULT_KEYS, FAULT_LABELS):
        scores, _ = scores_by_class[key]
        n = len(scores)
        x = np.arange(start, start + n)
        ax_time.plot(x, scores, color=COLORS[key], lw=1.0, alpha=0.85, label=label)
        ax_time.axvspan(start, start+n, alpha=0.04, color=COLORS[key])
        ax_time.text(start + n//2, 1.04, label, ha="center", fontsize=8.5,
                     color=COLORS[key], fontweight="bold")
        start += n + 5

    ax_time.axhline(threshold_norm, color="#E24B4A", lw=1.5, ls="--", alpha=0.8)
    ax_time.set_ylim(-0.05, 1.15)
    ax_time.set_xlabel("Observation window index (each window = 512 samples @ 1kHz = 0.5 sec)")
    ax_time.set_ylabel("Anomaly Score")
    ax_time.set_title("Live Anomaly Scores — Chronological View Across All Classes")

    # Overall stats
    all_fault_scores = np.concatenate([scores_by_class[k][0] for k in FAULT_KEYS[1:]])
    normal_scores    = scores_by_class["normal"][0]
    overall_det  = (all_fault_scores > threshold_norm).mean() * 100
    overall_fp   = (normal_scores > threshold_norm).mean() * 100
    fig.text(0.01, 0.01,
             f"  Overall fault detection rate: {overall_det:.1f}%  |  "
             f"False positive rate: {overall_fp:.1f}%  |  "
             f"Training windows: {N_NORMAL}  |  Test windows per class: {N_TEST}",
             fontsize=9.5, color="#333")

    plt.savefig("smartmill_isolation_forest.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✓ Saved: smartmill_isolation_forest.png")
    print(f"\n  RESULTS:")
    print(f"  Overall detection rate : {overall_det:.1f}%")
    print(f"  False positive rate    : {overall_fp:.1f}%")
    for key, label in zip(FAULT_KEYS[1:], FAULT_LABELS[1:]):
        det = (scores_by_class[key][0] > 0.5).mean() * 100
        print(f"  {label:20s}: {det:.1f}% detected")


def demo_full_confusion_matrix():
    """
    Figure 4 — Full supervised classifier evaluation (Random Forest stage 2).
    Uses labeled data to demonstrate what Stage 2 of the ML roadmap achieves.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    print("\n  Building labeled dataset for Stage 2 (Random Forest) …")
    X, y, y_labels = build_dataset(n_per_class=200)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    report = classification_report(y_test, y_pred, target_names=FAULT_LABELS, digits=3)
    print("\n  Classification Report (Stage 2 — Random Forest):\n")
    print(report)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    fig.suptitle("SmartMill Uganda — Stage 2 ML: Random Forest Fault Classification\n"
                 "(Trained on 70% labeled data, evaluated on 30% held-out test set)",
                 fontsize=13, fontweight="bold")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=FAULT_LABELS)
    disp.plot(ax=axes[0], colorbar=False, cmap="Blues")
    axes[0].set_title("Confusion Matrix", fontsize=11)
    axes[0].tick_params(axis="x", rotation=25)

    # Feature importance
    importances = clf.feature_importances_
    feat_names  = ["RMS","Peak","Std","Kurtosis","Crest F.","Skewness",
                   "FFT Freq1","FFT Amp1","FFT Freq2","FFT Amp2"]
    idx = np.argsort(importances)[::-1]
    axes[1].barh([feat_names[i] for i in idx[::-1]],
                 [importances[i] for i in idx[::-1]],
                 color="#378ADD", alpha=0.8)
    axes[1].set_xlabel("Feature Importance (mean decrease in impurity)")
    axes[1].set_title("Feature Importance — Which Signals Matter Most?", fontsize=11)

    acc = (y_pred == y_test).mean() * 100
    fig.text(0.01, 0.01, f"  Overall accuracy: {acc:.1f}%  |  "
             f"Training samples: {len(X_train)}  |  Test samples: {len(X_test)}",
             fontsize=10, color="#333")

    plt.savefig("smartmill_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  ✓ Saved: smartmill_confusion_matrix.png")


def demo_iso_thresholds():
    """
    Figure 5 — Show ISO 10816 threshold zones against sampled RMS values.
    Demonstrates rule-based (Stage 0) detection — the first line of defence.
    """
    print("\n  Sampling RMS values across all fault classes …")
    N = 150
    results = {}
    for key, label in zip(FAULT_KEYS, FAULT_LABELS):
        rms_vals = []
        for _ in range(N):
            sev = np.random.choice([0.7, 1.0, 1.4]) if key != "normal" else 1.0
            rms_vals.append(extract_features(generate_signal(key, sev))["rms"])
        results[key] = (np.array(rms_vals), label)

    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    fig.suptitle("SmartMill Uganda — ISO 10816 Rule-Based Detection (Stage 0)\n"
                 "Vibration RMS distribution across fault types vs. ISO threshold zones",
                 fontsize=13, fontweight="bold")

    # ISO zone bands
    ax.axhspan(0,   4,   alpha=0.12, color="#1D9E75", label="ISO Zone A — Normal (< 4 mm/s)")
    ax.axhspan(4,   7,   alpha=0.12, color="#EF9F27", label="ISO Zone B — Caution (4–7 mm/s)")
    ax.axhspan(7,   15,  alpha=0.12, color="#E24B4A", label="ISO Zone C — Warning (> 7 mm/s)")
    ax.axhline(4,   color="#EF9F27", lw=1.5, ls="--", alpha=0.8)
    ax.axhline(7,   color="#E24B4A", lw=1.5, ls="--", alpha=0.8)

    offsets = np.linspace(-0.3, 0.3, N)
    for i, key in enumerate(FAULT_KEYS):
        rms_vals, label = results[key]
        jitter = np.random.uniform(-0.25, 0.25, N)
        ax.scatter(i + jitter, rms_vals, s=14, alpha=0.55,
                   color=COLORS[key], label=f"{label} (median={np.median(rms_vals):.2f})")

    ax.set_xticks(range(len(FAULT_KEYS)))
    ax.set_xticklabels(FAULT_LABELS, fontsize=11)
    ax.set_ylabel("Vibration RMS (mm/s)", fontsize=11)
    ax.set_ylim(0, 16)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.set_title("Each point = one 512-sample analysis window from the ESP32 edge node")

    plt.savefig("smartmill_iso_thresholds.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("  ✓ Saved: smartmill_iso_thresholds.png")


# ═══════════════════════════════════════════════════════════════════════
#  INTERACTIVE MENU
# ═══════════════════════════════════════════════════════════════════════

MENU = """
╔══════════════════════════════════════════════════════════╗
║          SmartMill Uganda — Simulation Menu              ║
╠══════════════════════════════════════════════════════════╣
║  Signal Analysis                                         ║
║  [1] Normal operation signal                            ║
║  [2] Rotor imbalance signal                             ║
║  [3] Shaft misalignment signal                          ║
║  [4] Bearing degradation signal                         ║
║  [5] Motor overload signal                              ║
║                                                          ║
║  Comparison & ML                                         ║
║  [6] All faults side-by-side comparison                 ║
║  [7] Isolation Forest anomaly detection (Stage 1 ML)    ║
║  [8] Random Forest classifier + confusion matrix        ║
║  [9] ISO 10816 threshold zones (Stage 0 rule-based)     ║
║                                                          ║
║  [0] Run full presentation sequence (all demos)         ║
║  [q] Quit                                               ║
╚══════════════════════════════════════════════════════════╝
"""

FAULT_MAP = {
    "1": ("normal",    "Normal Operation"),
    "2": ("imbalance", "Rotor Imbalance"),
    "3": ("misalign",  "Shaft Misalignment"),
    "4": ("bearing",   "Bearing Degradation"),
    "5": ("overload",  "Motor Overload"),
}

def main():
    print("\n" + "═"*60)
    print("  SmartMill Uganda — Signal Processing & ML Demo")
    print("  Busitema University  |  April 2025")
    print("═"*60)

    while True:
        print(MENU)
        choice = input("  Enter choice: ").strip().lower()

        if choice == "q":
            print("  Exiting. Good luck on Monday!\n")
            break

        elif choice in FAULT_MAP:
            key, label = FAULT_MAP[choice]
            print(f"\n  Generating: {label} …")
            sev_input = input(f"  Severity level (0.5 – 2.0, default 1.0): ").strip()
            sev = float(sev_input) if sev_input else 1.0
            demo_single_fault(key, severity=sev)

        elif choice == "6":
            print("\n  Generating all-faults comparison figure …")
            demo_all_faults_comparison()

        elif choice == "7":
            print("\n  Running Isolation Forest simulation …")
            demo_isolation_forest()

        elif choice == "8":
            print("\n  Running Random Forest classification …")
            demo_full_confusion_matrix()

        elif choice == "9":
            print("\n  Generating ISO 10816 threshold visualisation …")
            demo_iso_thresholds()

        elif choice == "0":
            print("\n  Running full presentation sequence …")
            for key in FAULT_KEYS:
                print(f"\n  → {key}")
                demo_single_fault(key, severity=1.0)
            demo_all_faults_comparison()
            demo_iso_thresholds()
            demo_isolation_forest()
            demo_full_confusion_matrix()
            print("\n  ✓ All figures generated and saved.")

        else:
            print("  Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
