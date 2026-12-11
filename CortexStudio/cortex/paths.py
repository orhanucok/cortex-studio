"""File locations. Everything is relative to the UniversalBrain folder so the studio
keeps working if the folder is moved (override with the CORTEX_ROOT variable)."""

from __future__ import annotations

import os
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("CORTEX_ROOT", STUDIO.parent)).resolve()

MODEL_DIR = ROOT  # config.json + model.safetensors (local Universal Brain Base)
MODEL_WEIGHTS = MODEL_DIR / "model.safetensors"
MODEL_CONFIG = MODEL_DIR / "config.json"
SOURCE_DIR = ROOT / "source"
EEGMMIDB_DIR = ROOT / "files"
MNE_DATA = Path(os.environ.get("MNE_DATA", Path.home() / "mne_data"))
MNE_SAMPLE = MNE_DATA / "MNE-sample-data"

CACHE = STUDIO / "cache"
EMBED_CACHE = CACHE / "embeddings"
EPOCH_CACHE = CACHE / "epochs"
RESULTS = STUDIO / "results"
MODELS = STUDIO / "models"
FIGURES = RESULTS / "figures"


def ensure_dirs() -> None:
    for folder in (EMBED_CACHE, EPOCH_CACHE, RESULTS, MODELS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
