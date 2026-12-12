"""Your own EEG recording through Universal Brain: read any file MNE reads, match its
channels to 10-05 positions, embed fixed windows, and (optionally) a cautious
within-recording decoding check from the file's own annotations.

Nothing here touches EEGMMIDB, so it works before ``python -m cortex setup``.
"""

from __future__ import annotations

import re
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from . import ub

EXTENSIONS = (".edf", ".bdf", ".fif", ".fif.gz", ".gdf", ".set", ".cnt", ".vhdr")
UPLOAD_EXTENSIONS = ("edf", "bdf", "fif", "gdf", "set")  # single-file formats
_PREFIX = re.compile(r"^(EEG|eeg)[\s_-]+")
_SUFFIX = re.compile(r"[\s_-]+(REF|Ref|ref|LE|AVG|Avg|A1|A2|M1|M2|CZ|Cz)$")  # needs a separator


@dataclass
class Prepared:
    raw: mne.io.BaseRaw
    matched: dict[str, str]  # original name -> 10-05 name
    dropped: list[str]  # EEG channels without a known position
    notes: list[str] = field(default_factory=list)


def read_file(path: str | Path) -> mne.io.BaseRaw:
    return mne.io.read_raw(path, preload=True, verbose="ERROR")


def read_upload(name: str, payload: bytes) -> mne.io.BaseRaw:
    """An uploaded file (Streamlit gives bytes); MNE needs a real path with the suffix."""
    suffix = "".join(Path(name).suffixes[-2:]) if name.endswith(".gz") else Path(name).suffix
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(payload)
        return read_file(path)


def _clean(name: str) -> str:
    name = _PREFIX.sub("", name.strip().rstrip("."))
    if "-" in name and not _SUFFIX.search(name):  # bipolar "Fp1-F7": keep the first electrode
        name = name.split("-")[0]
    return _SUFFIX.sub("", name).strip().rstrip(".")


def prepare(raw: mne.io.BaseRaw) -> Prepared:
    """EEG channels with 3D positions. Keeps an existing montage when every EEG channel
    has one; otherwise matches names (case-insensitive, common prefixes/suffixes removed,
    EEGMMIDB-style 'Fc5.') to MNE's standard_1005 and drops what does not match."""
    raw = raw.copy()
    notes: list[str] = []
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    if not len(picks):  # EDF readers sometimes type everything as 'misc'
        notes.append("No channel typed as EEG; every channel was tried as EEG.")
        raw.set_channel_types({ch: "eeg" for ch in raw.ch_names}, verbose="ERROR")
        picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    raw.pick(picks)
    locs = np.array([ch["loc"][:3] for ch in raw.info["chs"]])
    if len(locs) and np.isfinite(locs).all() and (np.abs(locs).sum(1) > 0).all():
        notes.append("Kept the file's own electrode positions.")
        return Prepared(raw, {c: c for c in raw.ch_names}, [], notes)

    with warnings.catch_warnings():  # same montage as data.read_raw, for comparable positions
        warnings.simplefilter("ignore", FutureWarning)
        standard = mne.channels.make_standard_montage("standard_1005")
    lookup = {n.lower(): n for n in standard.ch_names}
    rename, seen = {}, set()
    for ch in raw.ch_names:
        target = lookup.get(_clean(ch).lower())
        if target and target not in seen:
            rename[ch] = target
            seen.add(target)
    dropped = [ch for ch in raw.ch_names if ch not in rename]
    if not rename:
        raise ValueError(
            "No channel name matches a 10-05 electrode (e.g. 'Fp1', 'C3', 'EEG Cz-REF'). "
            f"Channels in the file: {', '.join(raw.ch_names[:20])}")
    raw.pick(list(rename))
    raw.rename_channels(rename)
    raw.set_montage(standard, verbose="ERROR")
    notes.append(f"Positions from standard_1005 for {len(rename)} channels.")
    if dropped:
        notes.append(f"Dropped {len(dropped)} channels without a 10-05 name: {', '.join(dropped[:12])}"
                     + ("…" if len(dropped) > 12 else ""))
    if raw.info["sfreq"] < 150:
        notes.append(f"Sampling rate {raw.info['sfreq']:.0f} Hz is below the model's 0.1-75 Hz band "
                     "(it resamples to 200 Hz); high-frequency content is missing.")
    return Prepared(raw, rename, dropped, notes)


def window_starts(raw: mne.io.BaseRaw, window: float, step: float, max_windows: int | None = None) -> np.ndarray:
    starts = np.arange(0.0, raw.times[-1] - window + 1e-9, step)
    return starts[:max_windows] if max_windows else starts


def window_labels(raw: mne.io.BaseRaw, starts: np.ndarray, window: float) -> list[str]:
    """Annotation covering most of each window (ties: the earliest), '' if none."""
    ann = raw.annotations
    t0 = raw.first_time if ann.orig_time is not None else 0.0
    out = []
    for s in starts:
        best, cover = "", 0.0
        for onset, dur, desc in zip(ann.onset - t0, ann.duration, ann.description):
            overlap = min(s + window, onset + max(dur, 1e-6)) - max(s, onset)
            if overlap > cover + 1e-9:
                best, cover = str(desc), overlap
        out.append(best)
    return out


def embed(prep: Prepared, window: float = 4.0, step: float = 4.0, max_windows: int | None = 300,
          batch: int = 16) -> dict:
    """Universal Brain tokens of every window, pooled like the EEGMMIDB cache."""
    starts = window_starts(prep.raw, window, step, max_windows)
    if not len(starts):
        raise ValueError(f"Recording ({prep.raw.times[-1]:.1f} s) is shorter than one {window:g} s window.")
    tok = ub.embed_raw(prep.raw, starts, duration=window, batch=batch)
    return dict(
        starts=starts,
        labels=np.array(window_labels(prep.raw, starts, window)),
        channels=np.array(prep.raw.ch_names),
        glob=tok.mean(axis=(1, 2)).astype(np.float32),
        chan=tok.mean(axis=2).astype(np.float16),
        time=tok.mean(axis=1).astype(np.float16),
    )


def blocked_decoding(glob: np.ndarray, labels: np.ndarray, n_blocks: int = 5, min_per_class: int = 5,
                     n_permutations: int = 100, seed: int = 0) -> dict | None:
    """Logistic regression on the windows' annotation labels, cross-validated over
    contiguous blocks of time, with a label-permutation null. Windows of one recording
    are autocorrelated: this checks that the embedding carries the annotation, it does
    not estimate how a decoder would do on another session or person."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    keep = labels != ""
    counts = pd.Series(labels[keep]).value_counts()
    classes = counts[counts >= min_per_class].index.tolist()
    if len(classes) < 2:
        return None
    mask = np.isin(labels, classes)
    X, y = glob[mask], labels[mask]
    groups = np.minimum((np.arange(len(y)) * n_blocks) // len(y), n_blocks - 1)

    def score(yy) -> float:
        pred = np.empty(len(yy), dtype=object)
        for tr, te in GroupKFold(n_blocks).split(X, yy, groups):
            if len(set(yy[tr])) < 2:
                pred[te] = yy[tr][0]
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000))  # alpha = 1/C
            pred[te] = clf.fit(X[tr], yy[tr]).predict(X[te])
        return balanced_accuracy_score(yy, pred.astype(str))

    observed = score(y)
    rng = np.random.default_rng(seed)
    null = np.array([score(rng.permutation(y)) for _ in range(n_permutations)])
    return dict(
        classes=classes,
        counts=counts[classes].to_dict(),
        balanced_accuracy=observed,
        chance=1 / len(classes),
        null_mean=float(null.mean()),
        p_value=float((1 + (null >= observed).sum()) / (1 + len(null))),
        n_blocks=n_blocks,
        n_permutations=n_permutations,
    )


def save_npz(path: str | Path, result: dict, source: str) -> None:
    np.savez(path, **{k: v for k, v in result.items()}, source=np.array(source),
             model=np.array(ub.paths.MODEL_LABEL))
