"""Regenerate five model-result visualizations from recorded Modeling.ipynb outputs.

These are the rounded metrics reported by the project notebook, not a new
model fit. For full end-to-end reproduction, run Modeling.ipynb first and
compare/export its results. Requires: matplotlib, numpy.

Usage: python generate_model_figures.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent.parent / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 16, "axes.labelsize": 11,
    "savefig.dpi": 220, "axes.spines.top": False,
    "axes.spines.right": False,
})


def finish(fig, filename, footnote):
    fig.text(0.1, 0.012, footnote, size=9, alpha=0.7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUTPUT / filename, bbox_inches="tight")
    plt.close(fig)

# 1. Schedule-only logistic regression; 2025 validation.
metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
none = [0.758, 0.490, 0.026, 0.048]
balanced = [0.625, 0.340, 0.588, 0.431]
fig, ax = plt.subplots(figsize=(10, 5.7))
x = np.arange(len(metrics))
w = 0.34
b1 = ax.bar(x - w / 2, none, w, label="No balancing")
b2 = ax.bar(x + w / 2, balanced, w, label="Balanced")
ax.set_xticks(x, metrics)
ax.set_ylim(0, 0.9)
ax.set_ylabel("Score")
ax.set_title("Logistic Regression: Class Weight Comparison")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)
for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.3f", padding=3)
finish(fig, "01_logistic_class_weight_comparison.png", "2025 validation | Schedule-only features | Modeling.ipynb")

# 2. Decision Tree max depth; 2025 validation.
fig, ax = plt.subplots(figsize=(9, 5.5))
bars = ax.bar(["3", "5", "8"], [0.3793, 0.3875, 0.3864], width=0.5)
ax.set_ylim(0, 0.46)
ax.set_xlabel("Maximum tree depth")
ax.set_ylabel("F1-score")
ax.set_title("Decision Tree: Depth Comparison")
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)
ax.bar_label(bars, fmt="%.4f", padding=3)
finish(fig, "02_decision_tree_depth_comparison.png", "2025 validation | Modeling.ipynb")

# 3. Logistic regression weather feature ablation; 2025 validation.
fig, ax = plt.subplots(figsize=(10, 5.7))
labels = ["Schedule only", "+ Historical\nclimate", "+ Climate +\n6h TAF"]
bars = ax.bar(labels, [0.4309, 0.4333, 0.4399], width=0.55)
ax.set_ylim(0, 0.52)
ax.set_ylabel("F1-score")
ax.set_title("Logistic Regression: Weather Feature Comparison")
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)
ax.bar_label(bars, fmt="%.4f", padding=4)
finish(fig, "03_weather_feature_comparison.png", "2025 validation | 6h TAF is pre-departure information | Modeling.ipynb")

# 4. Confusion matrix for 2026 final test; threshold 0.5.
cm = np.array([[38178, 22937], [7118, 12575]])
fig, ax = plt.subplots(figsize=(8.8, 6.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["No delay", "Delay >= 15 min"])
ax.set_yticks([0, 1], ["No delay", "Delay >= 15 min"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("2026 Final Test: Confusion Matrix")
cellnames = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cellnames[i][j]}\n{cm[i, j]:,}",
                ha="center", va="center", weight="bold", fontsize=12,
                color="white" if im.norm(cm[i, j]) > 0.55 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Flights")
finish(fig, "04_arrival_delay_confusion_matrix.png", "Jan–Jul 2026 | n=80,808 | threshold=0.5 | Modeling.ipynb")

# 5. Final 2026 test metrics, calculated from confusion matrix.
tn, fp, fn, tp = 38178, 22937, 7118, 12575
accuracy = (tp + tn) / cm.sum()
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)
fig, ax = plt.subplots(figsize=(10, 5.6))
labels = ["Accuracy", "Precision", "Recall", "F1-score"]
values = [accuracy, precision, recall, f1]
bars = ax.bar(labels, values, width=0.57)
ax.set_ylim(0, 0.8)
ax.set_ylabel("Score")
ax.set_title("2026 Final Test: Arrival Delay Model Performance")
ax.grid(axis="y", alpha=0.18)
ax.set_axisbelow(True)
for bar, value in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.018,
            f"{value*100:.2f}%", ha="center", va="bottom", weight="bold")
finish(fig, "2026_final_test_metrics.png", "Jan–Jul 2026 | n=80,808 | threshold=0.5 | Modeling.ipynb")

print(f"Saved 5 PNGs to {OUTPUT}")
