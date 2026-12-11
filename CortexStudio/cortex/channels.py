"""Named electrode subsets (BrainRobust infrastructure and confound controls)."""

from __future__ import annotations

N4 = ["C3", "Cz", "C4", "FCz"]
N8 = ["C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4", "Pz"]
N16 = N8 + ["C1", "C2", "C5", "C6", "FC1", "FC2", "CP1", "CP2"]
N32 = N16 + ["F3", "Fz", "F4", "P3", "P4", "FC5", "FC6", "CP5", "CP6",
             "T7", "T8", "O1", "O2", "Oz", "FCz", "CPz"]

# Frontal / prefrontal sites carry eye-movement (EOG) activity. In EEGMMIDB participants
# look at the target on the screen edge, so a frontal-free control checks that decoding
# is not driven by gaze (NeuralBench reports a frontal EOG proxy at 54 %, chance 25 %).
FRONTAL_PREFIXES = ("Fp", "AF", "F")


def subset(name: str, all_channels: list[str]) -> list[str]:
    if name in ("all", "n64"):
        return list(all_channels)
    if name == "no_frontal":
        return [c for c in all_channels
                if not (c.startswith(FRONTAL_PREFIXES) and not c.startswith("FC")
                        and not c.startswith("FT"))]
    table = {"n4": N4, "n8": N8, "n16": N16, "n32": N32}
    if name not in table:
        raise KeyError(f"unknown channel set {name!r}")
    missing = set(table[name]) - set(all_channels)
    if missing:
        raise ValueError(f"channels {sorted(missing)} not in recording")
    return [c for c in all_channels if c in table[name]]  # keep file order


CHANNEL_SETS = ("all", "no_frontal", "n32", "n16", "n8", "n4")
