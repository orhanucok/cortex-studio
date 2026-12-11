"""BrainRobust: decoding vs number of electrodes (and a frontal-free EOG control).

    python scripts/run_robust.py --n 10 --sets n4 n8 n16 n32 all no_frontal

For each channel set: Universal Brain embeddings are computed from ONLY those electrodes
(input-level removal, cached per set) and CSP+LDA reads the same electrodes. Evaluation is
the participant-independent 4-class scheme of the pilot (same folds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cortex import channels, data, decoders, experiment, paths, ub  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--sets", nargs="*", default=["n4", "n8", "n16", "n32", "all", "no_frontal"])
    p.add_argument("--models", nargs="*", default=["CSP+LDA", "UB+LogReg"])
    p.add_argument("--task", default="4class")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    subjects = data.eligible_subjects(a.n)
    all_ch = data.channel_names()
    rows = []
    for cs in a.sets:
        picks = channels.subset(cs, all_ch)
        idx = [all_ch.index(c) for c in picks]
        print(f"== {cs}: {len(picks)} kanal", flush=True)
        if "UB+LogReg" in a.models or "UB+MLP" in a.models:
            for s in subjects:
                ub.embed_subject(s, cs, log=lambda m: None)
        sds = []
        raw_feats = ("mu_beta", "broad") if "EEGNet" in a.models else ("mu_beta",)
        for s in subjects:
            sd = experiment.load_subject(s, feats=raw_feats)
            for f in raw_feats:
                sd.features[f] = sd.features[f][:, idx]
            if any(m.startswith("UB") for m in a.models):
                e = ub.load_embeddings(s, cs)
                keep = ~e["meta"].is_rest.astype(bool).to_numpy()
                assert np.array_equal(e["meta"].trial_id.to_numpy()[keep], sd.meta.trial_id.to_numpy())
                sd.features["ub_glob"] = e["glob"][keep]
            sds.append(sd)
        by_subject = {sd.subject: part for sd, part in zip(sds, experiment._select(sds, a.task))}
        for fold, tr, va, te in experiment.cross_folds(sorted(by_subject), a.k):
            for name in a.models:
                m = decoders.make(name)
                if name == "CSP+LDA":
                    m.grid = [g for g in m.grid if g["n_components"] <= len(picks)] or [{"n_components": len(picks)}]
                Xtr, ytr = experiment._stack([by_subject[s] for s in tr], m.feature)
                Xva, yva = experiment._stack([by_subject[s] for s in va], m.feature)
                Xte, yte = experiment._stack([by_subject[s] for s in te], m.feature)
                m.fit(Xtr, ytr, Xva, yva)
                met = experiment.metrics(yte, m.predict(Xte), experiment.TASKS[a.task])
                rows.append(dict(channel_set=cs, n_channels=len(picks), model=name, fold=fold,
                                 balanced_accuracy=met["balanced_accuracy"], accuracy=met["accuracy"],
                                 macro_f1=met["macro_f1"]))
                print(f"   {name:10s} fold{fold} bal_acc={met['balanced_accuracy']:.3f}", flush=True)
    out = paths.RESULTS / "robust"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["task"] = a.task
    path = out / f"brainrobust_{a.task}{'_' + a.tag if a.tag else ''}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(path, index=False)
    print(df.groupby(["channel_set", "n_channels", "model"]).balanced_accuracy.agg(["mean", "std"]).round(3))
    print(f"Kaydedildi: {path}")


if __name__ == "__main__":
    main()
