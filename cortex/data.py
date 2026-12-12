"""PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB) access.

Design rules (see RESEARCH_LOG.md):
- R04/R08/R12: imagined left fist (T1) vs right fist (T2).
- R06/R10/R14: imagined both fists (T1) vs both feet (T2).
- T0 (rest) windows are kept, but always flagged ``is_rest`` and never given a motor label.
- One analysis window = [cue onset, cue onset + 4.0 s). Cues last 4.1-4.2 s and are
  back to back, so a window never contains two different trials.
- Channel names are standardized with ``mne.datasets.eegbci.standardize`` (e.g. 'Fc5.' ->
  'FC5') and positions come from MNE's ``standard_1005`` montage.
"""

from __future__ import annotations

import functools
import hashlib
import re
from dataclasses import dataclass

import mne
import numpy as np
import pandas as pd

from . import paths
from .i18n import BiDict, T

SFREQ = 160.0
WINDOW_S = 4.0
N_TIMES = int(SFREQ * WINDOW_S)  # 640 samples

MI_LEFT_RIGHT = (4, 8, 12)
MI_HANDS_FEET = (6, 10, 14)
MI_RUNS = tuple(sorted(MI_LEFT_RIGHT + MI_HANDS_FEET))
ME_LEFT_RIGHT = (3, 7, 11)
ME_HANDS_FEET = (5, 9, 13)
BASELINE_RUNS = BiDict({1: ("Eyes-open rest", "Göz açık dinlenme"), 2: ("Eyes-closed rest", "Göz kapalı dinlenme")})

CLASS_NAMES = ("left_hand", "right_hand", "both_hands", "both_feet")
CLASS_TR = BiDict({  # display names in the current UI language
    "left_hand": ("Left hand", "Sol el"),
    "right_hand": ("Right hand", "Sağ el"),
    "both_hands": ("Both hands", "İki el"),
    "both_feet": ("Both feet", "İki ayak"),
    "rest": ("Rest (T0)", "Dinlenme (T0)"),
})
REST = -1

# Known problematic recordings (different sampling rate / trial timing). NeuralBench's
# motor-imagery task and MOABB exclude them as well.
KNOWN_BAD = {88, 92, 100, 104}


def run_description(run: int) -> str:
    if run in BASELINE_RUNS:
        return BASELINE_RUNS[run]
    kind = T("Imagery", "Hayal") if run in MI_RUNS else T("Real movement", "Gerçek hareket")
    pair = (T("Left/right hand", "Sol/Sağ el") if run in MI_LEFT_RIGHT + ME_LEFT_RIGHT
            else T("Both hands/both feet", "İki el/İki ayak"))
    return f"{kind} — {pair}"


def code_to_label(run: int, code: str) -> int:
    """Motor class index of an annotation, or REST for T0. Only imagery runs are labelled."""
    if code == "T0":
        return REST
    if run in MI_LEFT_RIGHT:
        return {"T1": 0, "T2": 1}[code]
    if run in MI_HANDS_FEET:
        return {"T1": 2, "T2": 3}[code]
    raise ValueError(f"run {run} is not an imagery run")


def subject_id(subject: int) -> str:
    return f"S{subject:03d}"


def edf_path(subject: int, run: int):
    return paths.EEGMMIDB_DIR / subject_id(subject) / f"{subject_id(subject)}R{run:02d}.edf"


def list_subjects() -> list[int]:
    out = []
    for folder in sorted(paths.EEGMMIDB_DIR.glob("S[0-9][0-9][0-9]")):
        match = re.fullmatch(r"S(\d{3})", folder.name)
        if match:
            out.append(int(match.group(1)))
    return out


def read_raw(subject: int, run: int, preload: bool = True) -> mne.io.BaseRaw:
    """One EDF run with standardized 10-05 channel names and montage."""
    raw = mne.io.read_raw_edf(edf_path(subject, run), preload=preload, verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("standard_1005", on_missing="warn", verbose="ERROR")
    return raw


def run_events(raw: mne.io.BaseRaw, run: int) -> pd.DataFrame:
    """Annotations of one run with motor labels; windows exceeding the file are dropped."""
    rows = []
    end = raw.times[-1]
    for k, (onset, duration, code) in enumerate(
        zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description)
    ):
        if code not in ("T0", "T1", "T2"):
            continue
        label = code_to_label(run, code) if run in MI_RUNS else None
        rows.append(
            dict(
                run=run,
                event_index=k,
                onset=float(onset),
                duration=float(duration),
                code=code,
                label=REST if label is None else label,
                is_rest=code == "T0",
                complete=onset + WINDOW_S <= end + 1e-9,
            )
        )
    return pd.DataFrame(rows)


@dataclass
class SubjectCheck:
    subject: int
    eligible: bool
    reason: str
    sfreq: float
    n_channels: int
    n_task_trials: int
    n_rest_trials: int


def check_subject(subject: int) -> SubjectCheck:
    """Header-level eligibility check for the imagery experiment (no signal loaded)."""
    reasons, sfreqs, nchs = [], set(), set()
    n_task = n_rest = 0
    for run in MI_RUNS:
        path = edf_path(subject, run)
        if not path.is_file():
            reasons.append(f"R{run:02d} missing")
            continue
        raw = read_raw(subject, run, preload=False)
        sfreqs.add(raw.info["sfreq"])
        nchs.add(len(raw.ch_names))
        ev = run_events(raw, run)
        task = ev[~ev.is_rest & ev.complete]
        n_task += len(task)
        n_rest += int((ev.is_rest & ev.complete).sum())
        if len(task) < 14:
            reasons.append(f"R{run:02d}: {len(task)} task trials")
        short = ev[~ev.is_rest & (ev.duration < WINDOW_S)]
        if len(short):
            reasons.append(f"R{run:02d}: {len(short)} trials < {WINDOW_S}s")
    if subject in KNOWN_BAD:
        reasons.append("known problematic recording (excluded by NeuralBench/MOABB)")
    if sfreqs and sfreqs != {SFREQ}:
        reasons.append(f"sampling rate {sorted(sfreqs)}")
    if nchs and nchs != {64}:
        reasons.append(f"channel count {sorted(nchs)}")
    return SubjectCheck(
        subject=subject,
        eligible=not reasons,
        reason="; ".join(reasons) or "eligible",
        sfreq=min(sfreqs) if sfreqs else float("nan"),
        n_channels=max(nchs) if nchs else 0,
        n_task_trials=n_task,
        n_rest_trials=n_rest,
    )


def eligibility_cache():
    """One cache per dataset folder, so switching folders never reuses a stale table."""
    key = hashlib.md5(str(paths.EEGMMIDB_DIR).encode()).hexdigest()[:8]
    return paths.CACHE / f"eligibility_v2_{key}.csv"  # v2: English reasons


def eligibility_table(refresh: bool = False) -> pd.DataFrame:
    """Eligibility of every subject folder, cached in cache/eligibility_<folder hash>.csv."""
    paths.ensure_dirs()
    cache = eligibility_cache()
    if cache.is_file() and not refresh:
        return pd.read_csv(cache)
    table = pd.DataFrame([check_subject(s).__dict__ for s in list_subjects()])
    table.to_csv(cache, index=False)
    return table


def eligible_subjects(n: int | None = None) -> list[int]:
    table = eligibility_table()
    subjects = table.loc[table.eligible, "subject"].astype(int).tolist()
    return subjects[:n] if n else subjects


@functools.lru_cache(maxsize=1)
def channel_names() -> list[str]:
    """The 64 standardized channel names, in file order (identical in every subject)."""
    return read_raw(1, 4, preload=False).ch_names


@functools.lru_cache(maxsize=1)
def channel_positions() -> pd.DataFrame:
    """3D head-frame (m) and 2D topographic positions of the 64 electrodes."""
    raw = read_raw(1, 4, preload=False)
    pos3 = np.array([raw.info["chs"][i]["loc"][:3] for i in range(len(raw.ch_names))])
    layout = mne.channels.find_layout(raw.info, ch_type="eeg")
    pos2 = mne.channels.layout._find_topomap_coords(raw.info, picks="eeg")
    del layout
    # centre the projected montage so the drawn head circle encloses it symmetrically
    pos2 = pos2 - (pos2.max(0) + pos2.min(0)) / 2
    return pd.DataFrame(
        dict(ch=raw.ch_names, x=pos3[:, 0], y=pos3[:, 1], z=pos3[:, 2], tx=pos2[:, 0], ty=pos2[:, 1])
    )


BANDS = {"broad": (1.0, 40.0), "mu_beta": (8.0, 30.0)}


def subject_epochs(subject: int, band: str = "broad", include_rest: bool = True):
    """Windows [onset, onset + 4 s) of the six imagery runs, filtered on the continuous
    recording. Returns X (n, 64, 640) in volts, float32, and the trial table."""
    lo, hi = BANDS[band]
    xs, metas = [], []
    for run in MI_RUNS:
        raw = read_raw(subject, run)
        raw.filter(lo, hi, method="iir", verbose="ERROR")
        ev = run_events(raw, run)
        ev = ev[ev.complete & (include_rest | ~ev.is_rest)]
        data = raw.get_data()
        for _, row in ev.iterrows():
            start = int(round(row.onset * SFREQ))
            xs.append(data[:, start : start + N_TIMES])
        metas.append(ev)
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "subject", subject)
    meta["trial_id"] = [f"{subject_id(subject)}_R{r:02d}_{i:02d}" for r, i in zip(meta.run, meta.event_index)]
    return np.stack(xs).astype(np.float32), meta


def meta_arrays(meta: pd.DataFrame) -> dict:
    """Trial table as pickle-free npz arrays (text columns as unicode)."""
    out = {}
    for c in meta.columns:
        values = meta[c].to_numpy()
        if values.dtype == object:
            values = values.astype(str)
        out[f"meta_{c}"] = values
    return out


def cached_epochs(subject: int, band: str = "broad"):
    """subject_epochs, cached as .npz in cache/epochs."""
    paths.ensure_dirs()
    path = paths.EPOCH_CACHE / f"{subject_id(subject)}_{band}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as f:
            meta = pd.DataFrame({k[5:]: f[k] for k in f.files if k.startswith("meta_")})
            return f["X"], meta
    X, meta = subject_epochs(subject, band)
    np.savez_compressed(path, X=X, **meta_arrays(meta))
    return X, meta
