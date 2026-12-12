"""Publication-quality figures (matplotlib -> SVG/PDF/PNG) and tables (CSV/JSON/LaTeX)."""

from __future__ import annotations

import io
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data, experiment  # noqa: E402

MODEL_ORDER = ["CSP+LDA", "EEGNet", "UB+LogReg", "UB+MLP", "UB+LogReg (RA)"]
PALETTE = {"CSP+LDA": "#7F8C8D", "EEGNet": "#E67E22", "UB+LogReg": "#16A085", "UB+MLP": "#8E44AD",
           "UB+LogReg (RA)": "#2E86C1"}

STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "svg.fonttype": "none", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300,
}


def model_comparison(folds: pd.DataFrame, scheme="cross", metric="balanced_accuracy", tasks=None):
    tasks = tasks or [t for t in experiment.TASKS if t in folds.task.unique()]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(tasks), figsize=(2.4 * len(tasks), 2.4), sharey=True, squeeze=False)
        for ax, task in zip(axes[0], tasks):
            sub = folds[(folds.scheme == scheme) & (folds.task == task)]
            models = [m for m in MODEL_ORDER if m in sub.model.unique()]
            for i, m in enumerate(models):
                v = sub[sub.model == m][metric].to_numpy()
                ax.bar(i, v.mean(), 0.7, color=PALETTE[m], alpha=0.85)
                ax.errorbar(i, v.mean(), v.std(ddof=1) if len(v) > 1 else 0, color="k", lw=0.8, capsize=2)
                ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v, s=5, color="k", zorder=3)
            ax.axhline(1 / len(experiment.TASKS[task]), color="k", ls="--", lw=0.6)
            ax.set_xticks(range(len(models)), models, rotation=35, ha="right")
            ax.set_title({"4class": "4-class MI", "lr": "Left vs right hand", "hf": "Hands vs feet"}[task])
            ax.set_ylim(0, 1)
        axes[0][0].set_ylabel(metric.replace("_", " ").capitalize())
        fig.suptitle(f"{'Participant-independent' if scheme == 'cross' else 'Within-participant'} decoding "
                     "(mean ± SD over folds; dashed: chance)", fontsize=8, y=1.03)
    return fig


def confusion_grid(preds: pd.DataFrame, scheme="cross", task="4class"):
    names = {0: "L hand", 1: "R hand", 2: "Hands", 3: "Feet"}
    classes = experiment.TASKS[task]
    sub = preds[(preds.scheme == scheme) & (preds.task == task)]
    models = [m for m in MODEL_ORDER if m in sub.model.unique()]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), figsize=(2.1 * len(models), 2.2), squeeze=False)
        for ax, m in zip(axes[0], models):
            g = sub[sub.model == m]
            cm = pd.crosstab(g.y_true, g.y_pred).reindex(index=classes, columns=classes, fill_value=0).to_numpy()
            cmn = cm / cm.sum(1, keepdims=True)
            ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > 0.5 else "black")
            ax.set_xticks(range(len(classes)), [names[c] for c in classes], rotation=45, ha="right")
            ax.set_yticks(range(len(classes)), [names[c] for c in classes] if ax is axes[0][0] else [])
            ax.set_title(m)
            ax.set_xlabel("Predicted")
        axes[0][0].set_ylabel("True")
    return fig


def per_subject(per_subj: pd.DataFrame, scheme="cross", task="4class"):
    sub = per_subj[(per_subj.scheme == scheme) & (per_subj.task == task)]
    models = [m for m in MODEL_ORDER if m in sub.model.unique()]
    subjects = sorted(sub.subject.unique())
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.5, 2.4))
        for i, m in enumerate(models):
            g = sub[sub.model == m].set_index("subject").reindex(subjects)
            ax.plot(np.arange(len(subjects)) + (i - 1.5) * 0.12, g.accuracy, "o", ms=3, color=PALETTE[m], label=m)
        ax.axhline(1 / len(experiment.TASKS[task]), color="k", ls="--", lw=0.6)
        ax.set_xticks(range(len(subjects)), [data.subject_id(s) for s in subjects], rotation=45)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1)
        ax.legend(ncol=4, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    return fig


def to_bytes(fig, fmt: str) -> bytes:
    buf = io.BytesIO()
    with plt.rc_context(STYLE):
        fig.savefig(buf, format=fmt, bbox_inches="tight", dpi=300, pad_inches=0.05)
    return buf.getvalue()


def latex_table(summary: pd.DataFrame, scheme="cross", caption=None, label="tab:mi") -> str:
    sub = summary[summary.scheme == scheme].copy()
    rows = []
    for task in [t for t in experiment.TASKS if t in sub.task.unique()]:
        g = sub[sub.task == task].set_index("model")
        best = g.balanced_accuracy.max()
        for m in [m for m in MODEL_ORDER if m in g.index]:
            r = g.loc[m]
            ba = f"{r.balanced_accuracy:.3f} $\\pm$ {r.balanced_accuracy_sd:.3f}"
            if r.balanced_accuracy == best:
                ba = f"\\textbf{{{ba}}}"
            p = r.p_binomial
            ptxt = "$<$0.001" if p < 1e-3 else f"{p:.3f}"
            rows.append(f"{task} & {m} & {ba} & {r.accuracy:.3f} & {r.macro_f1:.3f} & {ptxt} & {r.decoder_latency_ms:.2f} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    cap = caption or ("Motor-imagery decoding on PhysioNet EEGMMIDB "
                      f"({'participant-independent' if scheme == 'cross' else 'within-participant'} evaluation). "
                      "Balanced accuracy is mean $\\pm$ SD over folds; $p$: one-sided binomial test of pooled "
                      "test accuracy against chance; latency: decoder only, one trial, CPU.")
    body = "\n".join(rows)
    return (
        "\\begin{table}[t]\n\\centering\n\\small\n"
        f"\\caption{{{cap}}}\n\\label{{{label}}}\n"
        "\\begin{tabular}{llccccc}\n\\toprule\n"
        "Task & Model & Bal. acc. & Acc. & Macro F1 & $p$ & Lat. (ms) \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n"
    )


def results_json(run: dict) -> str:
    return json.dumps(run["result"], indent=2, default=str)
