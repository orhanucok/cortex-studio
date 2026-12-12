"""Virtual mobile robot driven by motor-imagery decoder outputs.

- The robot's kinematics and arena are a SYNTHETIC simulation.
- Commands come from REAL classifier probabilities computed on recorded EEG (replay) with
  a model that never saw the replayed participant (cross-subject fold model), or — if a
  device is connected — from a live stream (``LiveEEGSource``). The two sources are kept
  apart and labelled in the UI.
- Below the confidence threshold the robot stops (fail-safe).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import data, paths

ACTIONS = {
    0: ("TURN_LEFT", "Sola dön"),
    1: ("TURN_RIGHT", "Sağa dön"),
    2: ("FORWARD", "İleri git"),
    3: ("BACKWARD", "Geri git"),
}
STOP = ("STOP", "Dur (düşük güven)")


@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    heading: float = math.pi / 2  # facing +y
    trail: list = field(default_factory=lambda: [(0.0, 0.0)])


@dataclass
class Arena:
    half: float = 3.0
    step_m: float = 0.5
    turn_rad: float = math.radians(45)


def decide(proba: np.ndarray, classes, threshold: float):
    """Action for one probability vector; STOP when max probability < threshold."""
    k = int(np.argmax(proba))
    conf = float(proba[k])
    cls = int(classes[k])
    if conf < threshold:
        return STOP, cls, conf
    return ACTIONS[cls], cls, conf


def step(state: RobotState, action: str, arena: Arena) -> RobotState:
    x, y, h = state.x, state.y, state.heading
    if action == "TURN_LEFT":
        h += arena.turn_rad
    elif action == "TURN_RIGHT":
        h -= arena.turn_rad
    elif action in ("FORWARD", "BACKWARD"):
        d = arena.step_m * (1 if action == "FORWARD" else -1)
        x = float(np.clip(x + d * math.cos(h), -arena.half, arena.half))
        y = float(np.clip(y + d * math.sin(h), -arena.half, arena.half))
    return RobotState(x, y, h, state.trail + [(x, y)])


# ---------------------------------------------------------------- decoders for replay

MISSING_MODELS = (
    "Bu deneyin eğitilmiş sınıflandırıcıları bu bilgisayarda yok (models/ klasörü git'e girmez; "
    "repoda yalnızca sonuç tabloları var). Yeniden eğitmek için: `python scripts/run_pilot.py`.")

def latest_pilot_dir() -> Path | None:
    marker = paths.RESULTS / "latest.txt"
    if not marker.is_file():
        return None
    res = json.loads((paths.RESULTS / marker.read_text(encoding="utf-8").strip() / "results.json").read_text(encoding="utf-8"))
    return paths.STUDIO / res["model_dir"]


def replay_model(subject: int, model_name: str = "UB+LogReg", task: str = "4class", model_dir: Path | None = None):
    """The cross-subject fold model whose TEST set contained ``subject`` (never trained on
    it), or the deployment model (all pilot subjects) for a subject outside the pilot."""
    model_dir = model_dir or latest_pilot_dir()
    if model_dir is None:
        raise FileNotFoundError("Kayıtlı pilot model yok; önce scripts/run_pilot.py çalıştırın.")
    if not model_dir.is_dir():
        raise FileNotFoundError(MISSING_MODELS)
    from .decoders import tag as _tag

    tag = _tag(model_name)
    fold_map = json.loads((model_dir / f"cross_{task}_fold_map.json").read_text())
    if str(subject) in fold_map:
        fold = fold_map[str(subject)]
        return joblib.load(model_dir / f"cross_{task}_{tag}_fold{fold}.joblib"), f"fold {fold} (S{subject:03d} test kümesindeydi)"
    deploy = model_dir / f"deploy_{task}_{tag}.joblib"
    if deploy.is_file():
        return joblib.load(deploy), "dağıtım modeli (pilot katılımcılarıyla eğitildi; bu katılımcıyı görmedi)"
    raise FileNotFoundError(f"S{subject:03d} için tutulmuş model yok")


def replay_trials(subject: int, runs, model, feature: str = "ub_glob") -> pd.DataFrame:
    """Time-ordered motor trials of ``runs`` with the decoder's real probabilities."""
    if feature in ("ub_glob", "ub_glob_ra"):
        from . import ub

        if ub.cache_path(subject).is_file():
            e = ub.load_embeddings(subject)
            meta, X = e["meta"], e["glob"]
        else:  # embed only the requested runs, live
            metas, Xs = [], []
            for run in runs:
                raw = data.read_raw(subject, run)
                ev = data.run_events(raw, run)
                ev = ev[ev.complete].reset_index(drop=True)
                tok = ub.embed_raw(raw, ev.onset.to_numpy())
                Xs.append(tok.mean(axis=(1, 2)))
                metas.append(ev.assign(subject=subject))
            meta, X = pd.concat(metas, ignore_index=True), np.concatenate(Xs)
        if feature == "ub_glob_ra":
            X = ub.rest_aligned(X, subject)
    else:
        X, meta = data.cached_epochs(subject, feature)
    keep = meta.run.isin(runs).to_numpy() & ~meta.is_rest.astype(bool).to_numpy()
    meta, X = meta[keep].reset_index(drop=True), X[keep]
    proba = model.predict_proba(X)
    out = meta[["run", "onset", "label"]].copy()
    out["label"] = out.label.astype(int)
    for i, c in enumerate(model.classes_):
        out[f"p_{int(c)}"] = proba[:, i]
    return out.sort_values(["run", "onset"]).reset_index(drop=True)


class LiveEEGSource:
    """Live EEG through Lab Streaming Layer (pylsl). No data is generated here: without a
    device/stream the source reports itself unavailable."""

    def __init__(self, stream_type: str = "EEG", timeout: float = 2.0):
        self.stream_type, self.timeout = stream_type, timeout

    @staticmethod
    def available() -> tuple[bool, str]:
        try:
            import pylsl  # noqa: F401
        except ImportError:
            return False, "pylsl kurulu değil (pip install pylsl) ve bağlı EEG cihazı yok."
        return True, "pylsl hazır"

    def find_streams(self):
        ok, msg = self.available()
        if not ok:
            return []
        import pylsl

        return pylsl.resolve_byprop("type", self.stream_type, timeout=self.timeout)
