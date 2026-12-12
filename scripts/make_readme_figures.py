"""README figure from the saved pilot results (no recomputation):

    python scripts/make_readme_figures.py [results/<run>]   -> docs/img/pilot_results.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STUDIO = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]) if len(sys.argv) > 1 else STUDIO / "results" / (STUDIO / "results" / "latest.txt").read_text().strip()
df = pd.read_csv(run / "summary.csv").query("scheme == 'cross'")
n_subjects = len(pd.read_csv(run / "per_subject.csv").subject.unique())

TASKS = [("lr", "Left vs right hand", 0.5), ("hf", "Both hands vs both feet", 0.5), ("4class", "4 classes", 0.25)]
MODELS = ["CSP+LDA", "EEGNet", "UB+LogReg", "UB+LogReg (RA)", "UB+MLP"]
COLORS = {"CSP+LDA": "#A0AEC0", "EEGNet": "#F6AD55", "UB+LogReg": "#4FD1C5", "UB+LogReg (RA)": "#63B3ED", "UB+MLP": "#9F7AEA"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=False)
for ax, (task, title, chance) in zip(axes, TASKS):
    sub = df[df.task == task].set_index("model").reindex(MODELS)
    x = range(len(MODELS))
    ax.bar(x, sub.balanced_accuracy, yerr=sub.balanced_accuracy_sd, color=[COLORS[m] for m in MODELS],
           capsize=3, edgecolor="none")
    ax.axhline(chance, ls=":", c="#444", lw=1)
    ax.text(1.0, chance, " chance", transform=ax.get_yaxis_transform(), ha="left", va="center",
            fontsize=8, color="#444", clip_on=False)
    ax.set_xticks(list(x), MODELS, rotation=30, ha="right", fontsize=8.5)
    ax.set_title(title, fontsize=11)
    ax.set_ylim(chance - 0.15 if chance > 0.3 else 0.1, max(0.85, float(sub.balanced_accuracy.max()) + 0.1))
    ax.spines[["top", "right"]].set_visible(False)
    for i, (v, sd) in enumerate(zip(sub.balanced_accuracy, sub.balanced_accuracy_sd)):
        ax.text(i, v + sd + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
fig.subplots_adjust(wspace=0.38)
axes[0].set_ylabel("Balanced accuracy (mean ± SD over 5 folds)")
fig.suptitle(f"Cross-subject motor imagery, PhysioNet EEGMMIDB pilot ({n_subjects} subjects, test subjects never seen in training)",
             fontsize=11, y=1.02)
fig.text(0.5, -0.15, "UB = frozen Universal Brain Base embeddings (mean token) + decoder; RA = rest-aligned. "
         "EEGMMIDB is in the model's pretraining corpus, so UB numbers are an optimistic bound.",
         ha="center", fontsize=8.5, color="#555")
out = STUDIO / "docs" / "img" / "pilot_results.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
print(out)
