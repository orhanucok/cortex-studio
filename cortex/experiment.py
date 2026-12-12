"""Motor-imagery decoding experiment with explicit leakage controls.

Two evaluation schemes, both participant-aware:

``cross``  participant-independent: subjects are split into K folds; fold k tests on its
           subjects, validates (model selection) on the next fold's subjects and trains on
           the rest. A subject is never in two of train / val / test.
``within`` participant-specific: for every subject, run pairs (R04,R06), (R08,R10),
           (R12,R14) rotate as test; the other two pairs train, with inner run-wise
           validation (train on one pair, validate on the other). Trials of one run are
           never split across sets.

Rest (T0) windows are excluded from the motor tasks.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from . import data, decoders, paths, ub
from .i18n import BiDict

TASKS = {
    "4class": (0, 1, 2, 3),
    "lr": (0, 1),
    "hf": (2, 3),
}
TASK_TR = BiDict({"4class": ("4 classes (left/right/both hands/feet)", "4 sınıf (sol/sağ/iki el/iki ayak)"),
                  "lr": ("Left vs right hand", "Sol el vs sağ el"), "hf": ("Both hands vs both feet", "İki el vs iki ayak")})
RUN_PAIRS = ((4, 6), (8, 10), (12, 14))


@dataclass
class SubjectData:
    subject: int
    meta: pd.DataFrame
    features: dict = field(default_factory=dict)


def load_subject(subject: int, feats=("mu_beta", "broad", "ub_glob"), channel_set="all") -> SubjectData:
    """Task trials only (rest excluded), every feature aligned on trial_id."""
    meta, features = None, {}
    for feat in feats:
        if feat in ("ub_glob", "ub_glob_ra"):
            emb = ub.load_embeddings(subject, channel_set)
            m, X = emb["meta"], emb["glob"]
            if feat == "ub_glob_ra":
                X = ub.rest_aligned(X, subject)
        else:
            X, m = data.cached_epochs(subject, feat)
        keep = ~m.is_rest.astype(bool).to_numpy()
        m, X = m[keep].reset_index(drop=True), X[keep]
        if meta is None:
            meta = m
        elif not np.array_equal(meta.trial_id.to_numpy(), m.trial_id.to_numpy()):
            raise RuntimeError(f"trial order differs between features for S{subject:03d}")
        features[feat] = X
    meta = meta.copy()
    meta["label"] = meta.label.astype(int)
    return SubjectData(subject, meta, features)


def metrics(y_true, y_pred, classes) -> dict:
    n_correct = int((y_true == y_pred).sum())
    return dict(
        n=int(len(y_true)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", labels=list(classes))),
        chance=1.0 / len(classes),
        p_binomial=float(binomtest(n_correct, len(y_true), 1.0 / len(classes), alternative="greater").pvalue),
        confusion=confusion_matrix(y_true, y_pred, labels=list(classes)).tolist(),
    )


def _select(sd_list, task):
    classes = TASKS[task]
    out = []
    for sd in sd_list:
        mask = sd.meta.label.isin(classes).to_numpy()
        out.append((sd.meta[mask].reset_index(drop=True), {k: v[mask] for k, v in sd.features.items()}))
    return out


def _stack(parts, feat):
    return np.concatenate([f[feat] for _, f in parts]), np.concatenate([m.label.to_numpy() for m, _ in parts])


def cross_folds(subjects, k):
    chunks = [list(c) for c in np.array_split(np.array(subjects), k)]
    for i in range(k):
        test, val = chunks[i], chunks[(i + 1) % k]
        train = [s for j, c in enumerate(chunks) if j not in (i, (i + 1) % k) for s in c]
        yield i, [int(s) for s in train], [int(s) for s in val], [int(s) for s in test]


class Recorder:
    def __init__(self):
        self.rows, self.preds, self.checks = [], [], []

    def check(self, name, ok, detail=""):
        self.checks.append(dict(check=name, ok=bool(ok), detail=detail))
        if not ok:
            raise AssertionError(f"leakage check failed: {name} {detail}")


def run_cross(sds, task, models, k, rec: Recorder, save_dir, log=print):
    by_subject = {sd.subject: part for sd, part in zip(sds, _select(sds, task))}
    classes = TASKS[task]
    fold_map = {}
    for fold, train, val, test in cross_folds(sorted(by_subject), k):
        rec.check(f"cross/{task}/fold{fold}: subject sets disjoint",
                  not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test)),
                  f"train={train} val={val} test={test}")
        ids = [set(by_subject[s][0].trial_id) for s in train + val]
        test_ids = set().union(*[set(by_subject[s][0].trial_id) for s in test])
        rec.check(f"cross/{task}/fold{fold}: no test trial in train/val", not (set().union(*ids) & test_ids))
        for s in test:
            fold_map[s] = fold
        for name in models:
            model = decoders.make(name)
            Xtr, ytr = _stack([by_subject[s] for s in train], model.feature)
            Xva, yva = _stack([by_subject[s] for s in val], model.feature)
            t = time.perf_counter()
            model.fit(Xtr, ytr, Xva, yva)
            fit_s = time.perf_counter() - t
            Xte, yte = _stack([by_subject[s] for s in test], model.feature)
            proba = model.predict_proba(Xte)
            pred = model.classes_[proba.argmax(1)]
            lat = decoders.latency_ms(model, Xte)
            m = metrics(yte, pred, classes)
            rec.rows.append(dict(scheme="cross", task=task, model=name, fold=fold, test_subjects=str(test),
                                 fit_seconds=fit_s, decoder_latency_ms=lat, params=json.dumps(model.params), **m))
            meta = pd.concat([by_subject[s][0] for s in test], ignore_index=True)
            for j, row in meta.iterrows():
                rec.preds.append(dict(scheme="cross", task=task, model=name, fold=fold, subject=int(row.subject),
                                      trial_id=row.trial_id, run=int(row.run), onset=float(row.onset),
                                      y_true=int(yte[j]), y_pred=int(pred[j]), confidence=float(proba[j].max()),
                                      **{f"p_{c}": float(proba[j][i]) for i, c in enumerate(model.classes_)}))
            joblib.dump(model, save_dir / f"cross_{task}_{decoders.tag(name)}_fold{fold}.joblib")
            log(f"    cross {task} fold{fold} {name:10s} bal_acc={m['balanced_accuracy']:.3f} "
                f"acc={m['accuracy']:.3f} f1={m['macro_f1']:.3f} fit={fit_s:.1f}s")
    (save_dir / f"cross_{task}_fold_map.json").write_text(json.dumps({str(k): v for k, v in fold_map.items()}))


def run_within(sds, task, models, rec: Recorder, log=print):
    classes = TASKS[task]
    for sd, (meta, feats) in zip(sds, _select(sds, task)):
        pair_of = {r: i for i, p in enumerate(RUN_PAIRS) for r in p}
        pair = meta.run.map(pair_of).to_numpy()
        for test_pair in range(3):
            a, b = [p for p in range(3) if p != test_pair]
            rec.check(f"within/{task}/S{sd.subject:03d}/test{test_pair}: runs disjoint",
                      not (set(meta.run[pair == test_pair]) & set(meta.run[pair != test_pair])))
            for name in models:
                model = decoders.make(name)
                X, y = feats[model.feature], meta.label.to_numpy()
                ia, ib, it = pair == a, pair == b, pair == test_pair
                t = time.perf_counter()
                if name == "EEGNet":
                    model.fit(X[ia], y[ia], X[ib], y[ib])
                else:
                    inner = [(X[ia], y[ia], X[ib], y[ib]), (X[ib], y[ib], X[ia], y[ia])]
                    model.fit(X[ia | ib], y[ia | ib], inner=inner)
                fit_s = time.perf_counter() - t
                proba = model.predict_proba(X[it])
                pred = model.classes_[proba.argmax(1)]
                m = metrics(y[it], pred, classes)
                rec.rows.append(dict(scheme="within", task=task, model=name, fold=test_pair,
                                     test_subjects=str([sd.subject]), fit_seconds=fit_s,
                                     decoder_latency_ms=decoders.latency_ms(model, X[it], 10),
                                     params=json.dumps(model.params), **m))
                for j, (_, row) in enumerate(meta[it].iterrows()):
                    rec.preds.append(dict(scheme="within", task=task, model=name, fold=test_pair,
                                          subject=sd.subject, trial_id=row.trial_id, run=int(row.run),
                                          onset=float(row.onset), y_true=int(y[it][j]), y_pred=int(pred[j]),
                                          confidence=float(proba[j].max()),
                                          **{f"p_{c}": float(proba[j][i]) for i, c in enumerate(model.classes_)}))
        log(f"    within {task} S{sd.subject:03d} done")


def ub_live_latency(subject: int, repeats: int = 5) -> dict:
    """End-to-end Universal Brain feature latency for ONE 4 s window, measured live."""
    model = ub.get_model()
    raw = data.read_raw(subject, 12)
    onset = float(raw.annotations.onset[1])
    t = time.perf_counter()
    inputs = model.processor(raw, starts=[onset], duration=data.WINDOW_S)
    proc_ms = (time.perf_counter() - t) * 1e3
    import torch

    times = []
    with torch.inference_mode():
        model.encoder(**inputs)  # warm-up
        for _ in range(repeats):
            t = time.perf_counter()
            model.encoder(**inputs)
            times.append(time.perf_counter() - t)
    return dict(processor_ms=proc_ms, encoder_ms=float(np.median(times) * 1e3), device=model.device)


def pretraining_overlap() -> dict:
    """Whether EEGMMIDB is in Universal Brain's pretraining corpus (NeuralBench registry)."""
    try:
        from neuralbench.plots._models import _PT_UNIVERSAL_BRAIN

        listed = "Schalk2004Bci2000" in _PT_UNIVERSAL_BRAIN
        n = len(_PT_UNIVERSAL_BRAIN)
    except Exception as exc:  # pragma: no cover
        return dict(listed=None, detail=f"could not read registry: {exc}")
    return dict(
        listed=listed,
        detail=(
            f"Schalk2004Bci2000 (EEGMMIDB) {'IS' if listed else 'is NOT'} among the {n} pretraining studies "
            "of Universal Brain (neuralbench registry; also source/universal_brain/configs/eeg.yaml, "
            "'extended' corpus). Pretraining is self-supervised (no motor labels), but the encoder may have "
            "seen these recordings; the released Base 'was trained on a subset' that is not documented "
            "per study, so overlap cannot be ruled out. UB results must be read as potentially optimistic."
        ),
    )


def system_info() -> dict:
    import torch

    return dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_build=torch.version.cuda,
        platform=platform.platform(),
    )


def run(subjects, tasks=("4class", "lr", "hf"), schemes=("cross", "within"), models=decoders.MODEL_NAMES,
        k=5, name="pilot", log=print):
    paths.ensure_dirs()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = paths.RESULTS / f"{name}_{stamp}"
    model_dir = paths.MODELS / f"{name}_{stamp}"
    out_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    rec = Recorder()
    log(f"Loading data: {len(subjects)} subjects")
    feats = tuple(sorted({decoders.make(m).feature for m in models}))
    sds = [load_subject(s, feats=feats) for s in subjects]
    rec.check("rest excluded from motor trials", all((sd.meta.label >= 0).all() for sd in sds))
    rec.check("window inside trial", all((sd.meta.duration >= data.WINDOW_S).all() for sd in sds),
              f"window={data.WINDOW_S}s, min trial duration="
              f"{min(sd.meta.duration.min() for sd in sds):.2f}s")
    t0 = time.perf_counter()
    for task in tasks:
        if "cross" in schemes:
            run_cross(sds, task, models, k, rec, model_dir, log)
        if "within" in schemes:
            run_within(sds, task, models, rec, log)
    live = None
    if any(f.startswith("ub") for f in feats):
        log("Measuring Universal Brain single-window latency")
        live = ub_live_latency(subjects[-1])
    folds = pd.DataFrame(rec.rows)
    preds = pd.DataFrame(rec.preds)
    folds.to_csv(out_dir / "folds.csv", index=False)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    summary = (folds.groupby(["scheme", "task", "model"])
               .agg(balanced_accuracy=("balanced_accuracy", "mean"), balanced_accuracy_sd=("balanced_accuracy", "std"),
                    accuracy=("accuracy", "mean"), macro_f1=("macro_f1", "mean"),
                    decoder_latency_ms=("decoder_latency_ms", "median"), n_folds=("fold", "count"))
               .reset_index())
    # pooled metrics over all test predictions (each trial tested exactly once per scheme)
    pooled = []
    for (scheme, task, model), g in preds.groupby(["scheme", "task", "model"]):
        m = metrics(g.y_true.to_numpy(), g.y_pred.to_numpy(), TASKS[task])
        pooled.append(dict(scheme=scheme, task=task, model=model, **m))
    pooled = pd.DataFrame(pooled)
    summary = summary.merge(pooled[["scheme", "task", "model", "n", "p_binomial", "confusion"]],
                            on=["scheme", "task", "model"])
    summary.to_csv(out_dir / "summary.csv", index=False)
    per_subject = (preds.assign(correct=preds.y_true == preds.y_pred)
                   .groupby(["scheme", "task", "model", "subject"]).correct.mean().reset_index(name="accuracy"))
    per_subject.to_csv(out_dir / "per_subject.csv", index=False)
    result = dict(
        name=name, stamp=stamp, subjects=list(map(int, subjects)), tasks=list(tasks), schemes=list(schemes),
        models=list(models), k_folds=k, window_s=data.WINDOW_S, runs=dict(lr=data.MI_LEFT_RIGHT, hf=data.MI_HANDS_FEET),
        leakage_checks=rec.checks, pretraining_overlap=pretraining_overlap(), ub_single_window_latency=live,
        ub_cache=[ub.load_embeddings(s)["info"] for s in subjects[:1]] if any(f.startswith("ub") for f in feats) else [],
        system=system_info(),
        duration_s=time.perf_counter() - t0, model_dir=str(model_dir.relative_to(paths.STUDIO)),
        summary=summary.to_dict(orient="records"),
    )
    (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    (paths.RESULTS / "latest.txt").write_text(out_dir.name, encoding="utf-8")
    log(f"Results: {out_dir}")
    return out_dir


def list_runs():
    return sorted([p for p in paths.RESULTS.iterdir() if (p / "results.json").is_file()], reverse=True) \
        if paths.RESULTS.is_dir() else []


def load_run(run_dir):
    run_dir = paths.RESULTS / run_dir if not hasattr(run_dir, "is_dir") else run_dir
    result = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    return dict(
        result=result,
        summary=pd.read_csv(run_dir / "summary.csv"),
        folds=pd.read_csv(run_dir / "folds.csv"),
        predictions=pd.read_csv(run_dir / "predictions.csv"),
        per_subject=pd.read_csv(run_dir / "per_subject.csv"),
        dir=run_dir,
    )
