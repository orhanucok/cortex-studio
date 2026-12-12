"""Cache Universal Brain Base embeddings for eligible EEGMMIDB subjects.

    python scripts/embed.py --n 10                 # pilot: first 10 eligible subjects
    python scripts/embed.py --all                  # every eligible subject (scales up)
    python scripts/embed.py --n 10 --channels n8   # BrainRobust channel subset
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cortex import channels, data, ub  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--all", action="store_true")
    p.add_argument("--subjects", type=int, nargs="*")
    p.add_argument("--channels", default="all", choices=channels.CHANNEL_SETS)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    subjects = a.subjects or data.eligible_subjects(None if a.all else a.n)
    model = ub.get_model()
    print(f"Universal Brain Base yüklendi: {model.load_seconds:.1f}s, cihaz={model.device}", flush=True)
    t0 = time.perf_counter()
    for k, s in enumerate(subjects, 1):
        t = time.perf_counter()
        emb = ub.embed_subject(s, a.channels, force=a.force, log=lambda m: print(m, flush=True))
        if a.channels == "all":
            ub.baseline_mean(s)  # R01 eyes-open baseline for rest alignment (RA)
        print(f"[{k}/{len(subjects)}] S{s:03d} {a.channels}: {len(emb['glob'])} pencere, "
              f"{time.perf_counter() - t:.1f}s", flush=True)
    print(f"Bitti: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
