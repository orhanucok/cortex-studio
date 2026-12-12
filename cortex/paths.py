"""File locations and the model to load.

Each setting is resolved in this order:
1. an environment variable (``CORTEX_MODEL``, ``CORTEX_EEGMMIDB``, ``MNE_DATA``);
2. ``cortex.toml`` next to ``app.py`` (written by ``python -m cortex setup``; not tracked);
3. auto-detection: a Universal Brain folder that contains this studio (the original
   layout: ``config.json`` + ``model.safetensors`` + ``files/S001``), then the
   folders ``setup`` downloads into (``weights/``, ``data/``), then MNE's default
   EEGMMIDB folder;
4. the released ``base`` model from the Hugging Face Hub, fetched on first use.

``MODEL`` is what ``universal_brain.load_encoder`` takes: a local release folder
(``config.json`` + ``model.safetensors``) or a released size (``xtiny`` ... ``base``).
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.environ.get("CORTEX_CONFIG", STUDIO / "cortex.toml"))
SIZES = ("xtiny", "tiny", "small", "base")
EEGBCI_SUBDIR = Path("MNE-eegbci-data") / "files" / "eegmmidb" / "1.0.0"


def _read_config() -> dict:
    if CONFIG_FILE.is_file():
        with CONFIG_FILE.open("rb") as f:
            return tomllib.load(f)
    return {}


CONFIG = _read_config()
# Original layout: the studio lives inside a downloaded Universal Brain folder.
LEGACY_ROOT = Path(os.environ.get("CORTEX_ROOT", STUDIO.parent)).resolve()

WEIGHTS = STUDIO / "weights"  # setup's download target for released checkpoints
DATA = STUDIO / "data"  # setup's download target for datasets


def _is_release(folder: Path) -> bool:
    return (folder / "config.json").is_file() and (folder / "model.safetensors").is_file()


def _resolve_model() -> str | Path:
    value = os.environ.get("CORTEX_MODEL") or CONFIG.get("model")
    if value:
        return value if value in SIZES else Path(value).expanduser().resolve()
    for folder in (LEGACY_ROOT, WEIGHTS / "universal-brain-base"):
        if _is_release(folder):
            return folder
    return "base"


MNE_DATA = Path(os.environ.get("MNE_DATA") or CONFIG.get("mne_data") or Path.home() / "mne_data").expanduser()


def _resolve_eegmmidb() -> Path:
    value = os.environ.get("CORTEX_EEGMMIDB") or CONFIG.get("eegmmidb")
    if value:
        return Path(value).expanduser().resolve()
    candidates = (LEGACY_ROOT / "files", DATA / EEGBCI_SUBDIR, MNE_DATA / EEGBCI_SUBDIR)
    for folder in candidates:
        if (folder / "S001").is_dir():
            return folder
    return DATA / EEGBCI_SUBDIR


MODEL: str | Path = _resolve_model()
MODEL_IS_LOCAL = isinstance(MODEL, Path)
MODEL_DIR: Path | None = MODEL if MODEL_IS_LOCAL else None
MODEL_LABEL = (f"universal-brain (local: {MODEL})" if MODEL_IS_LOCAL
               else f"universal-brain-{MODEL} (Hugging Face Hub)")
MODEL_WEIGHTS = MODEL_DIR / "model.safetensors" if MODEL_DIR else None
MODEL_CONFIG = MODEL_DIR / "config.json" if MODEL_DIR else None

EEGMMIDB_DIR = _resolve_eegmmidb()
MNE_SAMPLE = MNE_DATA / "MNE-sample-data"

CACHE = STUDIO / "cache"


def _size_of_model() -> str:
    """Released size of MODEL: the name itself, or the size suffix of a local folder as
    `setup` writes it (weights/universal-brain-tiny); the legacy local layout is base."""
    name = MODEL.name if MODEL_IS_LOCAL else str(MODEL)
    for size in sorted(SIZES, key=len, reverse=True):  # "xtiny" before "tiny"
        if name == size or name.endswith(f"-{size}"):
            return size
    return "base"


# Embeddings of a smaller released size never mix with the base model's.
MODEL_SIZE = _size_of_model()
_size_tag = "" if MODEL_SIZE == "base" else f"_{MODEL_SIZE}"
EMBED_CACHE = CACHE / f"embeddings{_size_tag}"
EPOCH_CACHE = CACHE / "epochs"
RESULTS = STUDIO / "results"
MODELS = STUDIO / "models"  # trained decoders (not the foundation model)
FIGURES = RESULTS / "figures"


def ensure_dirs() -> None:
    for folder in (EMBED_CACHE, EPOCH_CACHE, RESULTS, MODELS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)


def describe() -> dict:
    """Resolved settings, for ``cortex doctor`` and the dashboard."""
    return dict(
        config_file=str(CONFIG_FILE) if CONFIG_FILE.is_file() else None,
        model=str(MODEL),
        model_local=MODEL_IS_LOCAL,
        eegmmidb=str(EEGMMIDB_DIR),
        eegmmidb_present=(EEGMMIDB_DIR / "S001").is_dir(),
        mne_data=str(MNE_DATA),
        embed_cache=str(EMBED_CACHE),
    )
