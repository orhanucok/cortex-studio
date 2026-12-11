"""Pilot motor-imagery experiment (first N eligible EEGMMIDB participants).

    python scripts/run_pilot.py                      # 10 subjects, all models/tasks/schemes
    python scripts/run_pilot.py --all --schemes cross --models CSP+LDA UB+LogReg   # scale up

Needs the embedding cache (scripts/embed.py) for the UB models; epochs are cached on
first use. Writes results/<name>_<stamp>/ and models/<name>_<stamp>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from cortex import data, decoders, experiment, ub  # noqa: E402


def train_deploy(subjects, model_dir, task="4class", models=("UB+LogReg", "UB+MLP"), log=print):
    """Models trained on ALL listed subjects (last 20 % of subjects for validation), used
    by the robot for participants outside the pilot. Never evaluated on these subjects."""
    feats = tuple(sorted({decoders.make(m).feature for m in models}))
    sds = [experiment.load_subject(s, feats=feats) for s in subjects]
    parts = experiment._select(sds, task)
    n_val = max(1, len(parts) // 5)
    tr, va = parts[:-n_val], parts[-n_val:]
    for name in models:
        m = decoders.make(name)
        Xtr, ytr = experiment._stack(tr, m.feature)
        Xva, yva = experiment._stack(va, m.feature)
        m.fit(Xtr, ytr, Xva, yva)
        joblib.dump(m, model_dir / f"deploy_{task}_{decoders.tag(name)}.joblib")
        log(f"  deploy {task} {name}: {m.params}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--all", action="store_true")
    p.add_argument("--tasks", nargs="*", default=list(experiment.TASKS))
    p.add_argument("--schemes", nargs="*", default=["cross", "within"])
    p.add_argument("--models", nargs="*", default=list(decoders.MODEL_NAMES))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--name", default="pilot")
    a = p.parse_args()
    subjects = data.eligible_subjects(None if a.all else a.n)
    if any(m.startswith("UB") for m in a.models):
        missing = [s for s in subjects if not ub.cache_path(s).is_file()]
        if missing:
            sys.exit(f"Embedding önbelleği eksik: {missing}. Önce: python scripts/embed.py --subjects {' '.join(map(str, missing))}")
    t = time.perf_counter()
    out = experiment.run(subjects, a.tasks, a.schemes, a.models, a.k, a.name, log=lambda m: print(m, flush=True))
    res = experiment.load_run(out)
    if any(m.startswith("UB") for m in a.models):
        train_deploy(subjects, Path(experiment.paths.STUDIO / res["result"]["model_dir"]),
                     models=[m for m in a.models if m.startswith("UB")])
    s = res["summary"]
    print("\nÖZET (balanced accuracy, ortalama ± SS katlar üzerinde)")
    for _, r in s.sort_values(["scheme", "task", "balanced_accuracy"], ascending=[True, True, False]).iterrows():
        print(f"  {r.scheme:6s} {r.task:6s} {r.model:10s} {r.balanced_accuracy:.3f} ± {r.balanced_accuracy_sd:.3f}"
              f"  acc={r.accuracy:.3f} f1={r.macro_f1:.3f} p={r.p_binomial:.2g} lat={r.decoder_latency_ms:.2f}ms")
    print(f"Toplam süre: {(time.perf_counter() - t) / 60:.1f} dk")
    np.set_printoptions(precision=3)


if __name__ == "__main__":
    main()
