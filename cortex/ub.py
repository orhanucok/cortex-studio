"""Universal Brain (a local release folder or a released size from the Hugging Face Hub,
see ``paths.MODEL``) through its own API: ``load_processor`` and ``load_encoder`` from the
``universal_brain`` package. No re-implementation of the model.

Tokens come out as (windows, channels x 8 time patches, hidden) for a 4 s window, with
hidden = 768 for base (192 for tiny); the
token axis is channel-major (verified: named dims ('batch', 'space', 'time', 'hidden')).
The embedding cache keeps, per window:
- ``chan``  (n, C, 768) float16: mean over time patches, one vector per electrode;
- ``time``  (n, 8, 768) float16: mean over electrodes, one vector per 0.5 s patch;
- ``glob``  (n, 768)    float32: mean over every token (the standard frozen feature).
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import channels, data, paths
from .i18n import T

def license_note() -> str:
    return T("Universal Brain weights: CC BY-NC 4.0 (no commercial use); its code is MIT. "
             "Not for clinical diagnosis or decisions about a person.",
             "Universal Brain ağırlıkları CC BY-NC 4.0 (ticari kullanım yok); kaynak kodu MIT. "
             "Klinik tanı veya bireysel karar için kullanılamaz.")
_lock = threading.Lock()
_model: "UBModel | None" = None


def compute_device() -> str:
    import torch

    forced = os.environ.get("CORTEX_DEVICE")
    if forced:
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class UBModel:
    processor: object
    encoder: object
    device: str
    load_seconds: float


def get_model() -> UBModel:
    """Load processor + encoder once per process (thread safe)."""
    global _model
    with _lock:
        if _model is None:
            import torch
            from universal_brain import load_encoder, load_processor

            start = time.perf_counter()
            processor = load_processor(paths.MODEL, device="eeg")
            encoder = load_encoder(paths.MODEL, device="eeg", progress=False)
            device = compute_device()
            encoder = encoder.to(device).eval().requires_grad_(False)  # frozen; never toggle global grad mode
            _model = UBModel(processor, encoder, device, time.perf_counter() - start)
    return _model


def embed_raw(raw, starts, duration: float = data.WINDOW_S, batch: int = 32):
    """Tokens (n, C, T, hidden) float32 numpy for windows of ``raw`` at ``starts`` (s)."""
    import torch

    model = get_model()
    inputs = model.processor(raw, starts=list(map(float, starts)), duration=duration)
    n_ch = inputs["x"].shape[1]
    out = []
    with torch.inference_mode():
        for i in range(0, len(inputs["x"]), batch):
            part = {k: v[i : i + batch] for k, v in inputs.items()}
            tok = model.encoder(**part)
            out.append(tok.float().cpu().numpy())
    tokens = np.concatenate(out)
    return tokens.reshape(len(tokens), n_ch, -1, tokens.shape[-1])


def cache_path(subject: int, channel_set: str = "all"):
    return paths.EMBED_CACHE / f"{data.subject_id(subject)}_{channel_set}.npz"


def embed_subject(subject: int, channel_set: str = "all", force: bool = False, log=print):
    """Embed every complete window (task and rest) of the six imagery runs; cached."""
    paths.ensure_dirs()
    path = cache_path(subject, channel_set)
    if path.is_file() and not force:
        return load_embeddings(subject, channel_set)
    chans, times, globs, metas = [], [], [], []
    enc_seconds = 0.0
    n_windows = 0
    picks = None
    for run in data.MI_RUNS:
        raw = data.read_raw(subject, run)
        if channel_set != "all":
            picks = channels.subset(channel_set, raw.ch_names)
            raw.pick(picks)
        ev = data.run_events(raw, run)
        ev = ev[ev.complete].reset_index(drop=True)
        t0 = time.perf_counter()
        tok = embed_raw(raw, ev.onset.to_numpy())
        enc_seconds += time.perf_counter() - t0
        n_windows += len(ev)
        chans.append(tok.mean(axis=2).astype(np.float16))
        times.append(tok.mean(axis=1).astype(np.float16))
        globs.append(tok.mean(axis=(1, 2)).astype(np.float32))
        metas.append(ev)
        log(f"  {data.subject_id(subject)} R{run:02d}: {len(ev)} windows, tokens {tok.shape}")
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "subject", subject)
    meta["trial_id"] = [f"{data.subject_id(subject)}_R{r:02d}_{i:02d}" for r, i in zip(meta.run, meta.event_index)]
    info = dict(
        subject=subject,
        channel_set=channel_set,
        channels=picks or data.channel_names(),
        window_s=data.WINDOW_S,
        device=get_model().device,
        seconds_per_window=enc_seconds / max(n_windows, 1),
        model=paths.MODEL_LABEL,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    np.savez(
        path,
        chan=np.concatenate(chans),
        time=np.concatenate(times),
        glob=np.concatenate(globs),
        info=json.dumps(info),
        **data.meta_arrays(meta),
    )
    return load_embeddings(subject, channel_set)


def load_embeddings(subject: int, channel_set: str = "all") -> dict:
    with np.load(cache_path(subject, channel_set), allow_pickle=False) as f:
        out = {k: f[k] for k in ("chan", "time", "glob")}
        out["info"] = json.loads(str(f["info"]))
        out["meta"] = pd.DataFrame({k[5:]: f[k] for k in f.files if k.startswith("meta_")})
    return out


BASELINE_RUN = 1  # eyes-open resting baseline, recorded before any task run


def baseline_mean(subject: int, force: bool = False) -> np.ndarray:
    """Mean global embedding of the subject's eyes-open baseline run (R01), in
    non-overlapping 4 s windows. Unlabelled calibration data, separate from every motor
    run, used for rest alignment (RA). Cached as S###_baseline.npz."""
    paths.ensure_dirs()
    path = paths.EMBED_CACHE / f"{data.subject_id(subject)}_baseline.npz"
    if path.is_file() and not force:
        with np.load(path) as f:
            return f["glob"].mean(0)
    raw = data.read_raw(subject, BASELINE_RUN)
    starts = np.arange(0.0, raw.times[-1] - data.WINDOW_S, data.WINDOW_S)
    tok = embed_raw(raw, starts)
    glob = tok.mean(axis=(1, 2)).astype(np.float32)
    np.savez(path, glob=glob, starts=starts)
    return glob.mean(0)


def rest_aligned(glob: np.ndarray, subject: int) -> np.ndarray:
    return glob - baseline_mean(subject)[None]


def cached_subjects(channel_set: str = "all") -> list[int]:
    out = []
    for p in paths.EMBED_CACHE.glob(f"S*_{channel_set}.npz"):
        out.append(int(p.name[1:4]))
    return sorted(out)
