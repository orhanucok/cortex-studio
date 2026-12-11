"""Spectral analysis and scalp interpolation helpers (real signals only)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import griddata
from scipy.signal import welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha/mu": (8, 13), "beta": (13, 30), "gamma": (30, 45)}


def psd(x: np.ndarray, sfreq: float, fmax: float = 60.0):
    """Welch PSD per channel, x: (channels, samples). Returns freqs, psd (V^2/Hz)."""
    nperseg = int(min(x.shape[-1], 2 * sfreq))
    f, p = welch(x, fs=sfreq, nperseg=nperseg, axis=-1)
    keep = f <= fmax
    return f[keep], p[..., keep]


def band_power(freqs, p, band):
    lo, hi = band
    m = (freqs >= lo) & (freqs < hi)
    return np.trapezoid(p[..., m], freqs[m], axis=-1)


def interpolate_scalp(tx, ty, values, res: int = 120, radius: float | None = None):
    """Grid of values interpolated inside the head circle (for 2D topographies)."""
    tx, ty, values = map(np.asarray, (tx, ty, values))
    r = radius or float(np.max(np.hypot(tx, ty)) * 1.08)
    gx, gy = np.meshgrid(np.linspace(-r, r, res), np.linspace(-r, r, res))
    gz = griddata((tx, ty), values, (gx, gy), method="cubic")
    near = griddata((tx, ty), values, (gx, gy), method="nearest")
    gz = np.where(np.isnan(gz), near, gz)
    gz[np.hypot(gx, gy) > r] = np.nan
    return gx[0], gy[:, 0], gz, r


def erd_ers(task: np.ndarray, rest: np.ndarray, sfreq: float, band=(8, 13)):
    """Event-related (de)synchronisation in % per channel: (P_task - P_rest) / P_rest."""
    f, pt = psd(task, sfreq)
    _, pr = psd(rest, sfreq)
    bt = band_power(f, pt.mean(0), band)
    br = band_power(f, pr.mean(0), band)
    return 100 * (bt - br) / br
