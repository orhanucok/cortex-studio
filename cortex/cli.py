"""Command line: ``python -m cortex <command>`` (or ``cortex <command>`` after
``pip install -e .``).

    setup    download the model and EEGMMIDB subjects, write cortex.toml, run doctor
    doctor   report the environment and embed one real window as a smoke test
    studio   start the Streamlit app
    embed    embed your own recording (EDF, BDF, FIF, GDF, SET, ...) to an .npz
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from . import paths

IMAGERY_RUNS = (1, 2, 4, 6, 8, 10, 12, 14)  # eyes-open/closed baselines + the six imagery runs
ALL_RUNS = tuple(range(1, 15))
LICENSE_TEXT = """\
Universal Brain weights (facebook/universal-brain-{size}) are released by Meta under
CC BY-NC 4.0: non-commercial use only, with attribution. Cortex Studio is not affiliated
with Meta. The model is for research, not for clinical diagnosis or decisions about a
person. Licence: https://creativecommons.org/licenses/by-nc/4.0/"""


def _parse_subjects(text: str) -> list[int]:
    out: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-"))
            out.update(range(a, b + 1))
        elif part:
            out.add(int(part))
    bad = [s for s in out if not 1 <= s <= 109]
    if bad:
        raise SystemExit(f"EEGMMIDB subjects are 1-109; got {bad}")
    return sorted(out)


def _write_config(values: dict) -> None:
    current = dict(paths.CONFIG)
    current.update({k: str(v) for k, v in values.items() if v is not None})
    lines = ["# Written by `python -m cortex setup`. Environment variables override it.",
             "# model: a local release folder, or one of xtiny, tiny, small, base (Hugging Face Hub)"]
    for key, value in current.items():
        lines.append(f"{key} = '{value}'")  # TOML literal string: backslashes stay as they are
    paths.CONFIG_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {paths.CONFIG_FILE}")


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print("  (not interactive: pass --yes to accept)")
        return False
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes", "e", "evet")


def setup_model(size: str, assume_yes: bool) -> str | None:
    print(f"\n[model] universal-brain-{size}")
    if size == "base" and paths.MODEL_IS_LOCAL:
        print(f"  already present: {paths.MODEL}")
        return None
    target = paths.WEIGHTS / f"universal-brain-{size}"
    if (target / "model.safetensors").is_file():
        print(f"  already downloaded: {target}")
        return str(target)
    print(LICENSE_TEXT.format(size=size))
    if not _confirm("Download the weights and accept these terms?", assume_yes):
        print("  skipped; the model will be fetched from the Hub on first use instead.")
        return None
    from huggingface_hub import snapshot_download

    snapshot_download(f"facebook/universal-brain-{size}", local_dir=target,
                      allow_patterns=["config.json", "model.safetensors", "README.md"])
    print(f"  saved to {target}")
    return str(target)


def setup_data(subjects: list[int], runs: tuple[int, ...], data_dir: Path | None) -> str | None:
    print(f"\n[data] PhysioNet EEGMMIDB: {len(subjects)} subjects x {len(runs)} runs")
    current = paths.EEGMMIDB_DIR
    managed = current.parts[-len(paths.EEGBCI_SUBDIR.parts):] == paths.EEGBCI_SUBDIR.parts
    if data_dir is None and (current / "S001").is_dir() and not managed:
        missing = [s for s in subjects if not (current / f"S{s:03d}").is_dir()]
        print(f"  using the existing folder {current} ({len(missing)} of the requested subjects missing)")
        return None
    base = Path(data_dir).expanduser().resolve() if data_dir else (
        Path(*current.parts[:-len(paths.EEGBCI_SUBDIR.parts)]) if managed else paths.DATA)
    import mne

    t0 = time.perf_counter()
    for i, s in enumerate(subjects, 1):
        mne.datasets.eegbci.load_data(s, list(runs), path=str(base), update_path=False, verbose="ERROR")
        print(f"  S{s:03d} ok ({i}/{len(subjects)})", flush=True)
    folder = base / paths.EEGBCI_SUBDIR
    size = sum(p.stat().st_size for p in folder.rglob("*.edf")) / 2**20
    print(f"  {folder}: {size:.0f} MB, {time.perf_counter() - t0:.0f} s")
    for stale in paths.CACHE.glob("eligibility_*.csv"):  # the subject list may have changed
        stale.unlink()
    return str(folder)


def cmd_setup(args) -> int:
    print("Cortex Studio setup")
    values = {}
    if not args.skip_model:
        values["model"] = setup_model(args.model, args.yes)
    if not args.skip_data:
        subjects = list(range(1, 110)) if args.all else _parse_subjects(args.subjects)
        if 1 not in subjects:  # S001 R04 is the channel/montage reference of the studio
            subjects.insert(0, 1)
            print("  (S001 added: the studio reads channel names and positions from it)")
        runs = ALL_RUNS if args.runs == "all" else IMAGERY_RUNS
        values["eegmmidb"] = setup_data(subjects, runs, args.data_dir)
    if any(v is not None for v in values.values()):
        _write_config(values)
    print("\nDone. Restart Python (or the studio) so the new paths load, then run:"
          "\n  python -m cortex doctor\n  python -m cortex studio")
    return 0


def _version(pkg: str) -> str:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "MISSING"


def cmd_doctor(args) -> int:
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}")
    if sys.version_info < (3, 12):
        print("  !! universal-brain needs Python 3.12+"); ok = False
    for pkg in ("universal-brain", "torch", "mne", "streamlit", "plotly", "scikit-learn", "snntorch"):
        v = _version(pkg)
        ok &= v != "MISSING"
        print(f"  {pkg:16s} {v}")
    import torch

    print(f"  CUDA available: {torch.cuda.is_available()} (torch build CUDA {torch.version.cuda})")
    print("\nPaths")
    for k, v in paths.describe().items():
        print(f"  {k:16s} {v}")
    if not paths.describe()["eegmmidb_present"]:
        print("  !! EEGMMIDB missing: run `python -m cortex setup`")
    if args.no_embed:
        return 0 if ok else 1
    print("\nSmoke test: one real 4 s window through Universal Brain")
    from . import ub, userdata

    if args.file:
        raw = userdata.prepare(userdata.read_file(args.file)).raw
    elif paths.describe()["eegmmidb_present"]:
        from . import data

        raw = data.read_raw(1, 4)
    else:
        print("  skipped: no recording (give --file or run setup)")
        return 1
    t0 = time.perf_counter()
    tok = ub.embed_raw(raw, [0.0])
    model = ub.get_model()
    print(f"  tokens {tok.shape} on {model.device}; load {model.load_seconds:.1f} s, "
          f"total {time.perf_counter() - t0:.1f} s; finite: {bool((tok == tok).all())}")
    return 0 if ok else 1


def cmd_studio(args) -> int:
    if not (paths.STUDIO / "app.py").is_file():
        print("app.py not found next to the cortex package: install from a clone with `pip install -e .`")
        return 1
    cmd = [sys.executable, "-m", "streamlit", "run", str(paths.STUDIO / "app.py"),
           "--server.port", str(args.port)]
    if args.headless:
        cmd += ["--server.headless", "true"]
    return subprocess.call(cmd, cwd=paths.STUDIO)


def cmd_embed(args) -> int:
    from . import userdata

    prep = userdata.prepare(userdata.read_file(args.file))
    for note in prep.notes:
        print(f"  {note}")
    res = userdata.embed(prep, args.window, args.step or args.window, args.max_windows)
    out = Path(args.out or Path(args.file).with_suffix(".ub.npz"))
    userdata.save_npz(out, res, str(args.file))
    print(f"{len(res['starts'])} windows -> {out} (glob {res['glob'].shape}, chan {res['chan'].shape})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cortex", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("setup", help="download the model and data, write cortex.toml")
    p.add_argument("--model", default="base", choices=paths.SIZES, help="released size (default base)")
    p.add_argument("--subjects", default="1-10", help="EEGMMIDB subjects, e.g. 1-10 or 1,2,7 (default 1-10)")
    p.add_argument("--all", action="store_true", help="all 109 subjects (~1.9 GB with the default runs)")
    p.add_argument("--runs", default="imagery", choices=("imagery", "all"),
                   help="imagery: baselines + 6 imagery runs (default); all: 14 runs")
    p.add_argument("--data-dir", type=Path, help="where to put the dataset (default ./data)")
    p.add_argument("--skip-model", action="store_true")
    p.add_argument("--skip-data", action="store_true")
    p.add_argument("--yes", "-y", action="store_true", help="accept the model licence without a prompt")
    p.set_defaults(func=cmd_setup)

    p = sub.add_parser("doctor", help="check the environment and run a one-window smoke test")
    p.add_argument("--no-embed", action="store_true", help="skip the model smoke test")
    p.add_argument("--file", help="use this recording for the smoke test")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("studio", help="start the web app")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--headless", action="store_true", help="do not open a browser")
    p.set_defaults(func=cmd_studio)

    p = sub.add_parser("embed", help="embed your own recording into an .npz")
    p.add_argument("file")
    p.add_argument("--window", type=float, default=4.0, help="window length in seconds (default 4)")
    p.add_argument("--step", type=float, help="step between windows (default: the window, no overlap)")
    p.add_argument("--max-windows", type=int, help="embed at most this many windows")
    p.add_argument("--out", help="output .npz (default <file>.ub.npz)")
    p.set_defaults(func=cmd_embed)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
