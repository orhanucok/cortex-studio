"""Core tests (run: python tests/test_core.py  — or pytest if installed).

They use the real dataset files and, for the model test, the local checkpoint."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from cortex import channels, data, decoders, experiment, robot, snn, worldmodel  # noqa: E402


def test_channels_standardized():
    chs = data.channel_names()
    assert len(chs) == 64 and len(set(chs)) == 64
    assert {"C3", "Cz", "C4", "FCz", "Fp1", "O2"} <= set(chs)
    assert not any(c.endswith(".") for c in chs)
    pos = data.channel_positions()
    assert np.isfinite(pos[["x", "y", "z"]].to_numpy()).all()


def test_labels_and_rest_separate():
    raw = data.read_raw(1, 4, preload=False)
    ev = data.run_events(raw, 4)
    assert set(ev[ev.code == "T1"].label) == {0} and set(ev[ev.code == "T2"].label) == {1}
    assert set(ev[ev.is_rest].label) == {data.REST}
    raw = data.read_raw(1, 6, preload=False)
    ev = data.run_events(raw, 6)
    assert set(ev[ev.code == "T1"].label) == {2} and set(ev[ev.code == "T2"].label) == {3}


def test_windows_do_not_mix_trials():
    raw = data.read_raw(1, 4, preload=False)
    ev = data.run_events(raw, 4).sort_values("onset")
    gaps = np.diff(ev.onset.to_numpy())
    assert (gaps >= data.WINDOW_S).all(), "a 4 s window would overlap the next annotation"


def test_eligibility_excludes_bad():
    elig = data.eligibility_table()
    bad = set(elig[~elig.eligible.astype(bool)].subject)
    present = set(elig.subject)  # `setup` may have fetched only some subjects
    assert data.KNOWN_BAD & present <= bad
    first = [s for s in range(1, 11) if s in present]
    assert data.eligible_subjects(10)[: len(first)] == first


def test_cross_folds_disjoint():
    subs = list(range(1, 11))
    seen_test = []
    for _, tr, va, te in experiment.cross_folds(subs, 5):
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
        assert sorted(tr + va + te) == subs
        seen_test += te
    assert sorted(seen_test) == subs  # every subject tested exactly once


def test_channel_subsets():
    chs = data.channel_names()
    for name, n in (("n4", 4), ("n8", 8), ("n16", 16), ("n32", 32), ("all", 64)):
        assert len(channels.subset(name, chs)) == n
    nf = channels.subset("no_frontal", chs)
    assert not any(c.startswith(("Fp", "AF")) for c in nf) and "FC3" in nf and "F3" not in nf


def test_decoder_learns_separable_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 768)).astype(np.float32)
    y = rng.permutation(np.repeat([0, 1], 100))
    X[y == 1, :20] += 2.0
    m = decoders.make("UB+LogReg").fit(X[:100], y[:100], X[100:150], y[100:150])
    assert (m.predict(X[150:]) == y[150:]).mean() > 0.8


def test_robot_stops_on_low_confidence():
    (action, _), _, _ = robot.decide(np.array([0.3, 0.3, 0.2, 0.2]), np.array([0, 1, 2, 3]), 0.4)
    assert action == "STOP"
    (action, _), cls, _ = robot.decide(np.array([0.1, 0.7, 0.1, 0.1]), np.array([0, 1, 2, 3]), 0.4)
    assert action == "TURN_RIGHT" and cls == 1
    s = robot.step(robot.RobotState(), "FORWARD", robot.Arena())
    assert abs(s.y - 0.5) < 1e-9


def test_lif_and_delta():
    out = snn.simulate_lif(20, 5, 100.0)
    assert out["spikes"].shape[1] == 25 and out["rates"].mean() > 0
    enc = snn.delta_encode(np.array([[0, 5, 11, 2]]), 5.0)
    assert enc[:, 0].sum() == 2 and enc[:, 1].sum() == 1


def test_world_model_plans_to_goal():
    env = worldmodel.PointMass2D()
    S, A, S2 = worldmodel.collect_rollouts(env, 20)
    m = worldmodel.LinearDynamics().fit(S, A, S2)
    assert m.r2 > 0.99
    traj = worldmodel.run_mpc(worldmodel.PointMass2D(), m, worldmodel.CEMPlanner(), np.array([1.0, 1.0]), 40)
    assert np.linalg.norm(traj[-1, :2] - [1, 1]) < 0.3


def test_userdata_channel_matching():
    from cortex import userdata

    cases = {"EEG Fp1-REF": "Fp1", "Fp1-F7": "Fp1", "Cz": "Cz", "Fc5.": "Fc5", "EEG T3-LE": "T3", "Oz-A1": "Oz"}
    for name, want in cases.items():
        assert userdata._clean(name) == want, (name, userdata._clean(name))
    prep = userdata.prepare(data.read_raw(1, 4, preload=True))  # has positions already
    assert len(prep.raw.ch_names) == 64 and not prep.dropped
    import mne

    raw = mne.io.read_raw_edf(data.edf_path(1, 4), preload=True, verbose="ERROR")  # 'Fc5.' names, no montage
    prep = userdata.prepare(raw)
    assert len(prep.raw.ch_names) == 64 and "FC5" in prep.raw.ch_names
    labels = userdata.window_labels(raw, np.array([0.0, 4.2]), 4.0)
    assert labels[0] == "T0" and labels[1] in ("T1", "T2")


def test_cli_and_paths():
    from cortex import cli, paths

    assert cli._parse_subjects("1-3,7") == [1, 2, 3, 7]
    try:
        cli._parse_subjects("0-2")
        raise AssertionError("subject 0 accepted")
    except SystemExit:
        pass
    d = paths.describe()
    assert d["eegmmidb_present"] and paths.EEGMMIDB_DIR.is_dir()
    assert paths.MODEL in paths.SIZES or (paths.MODEL / "config.json").is_file()


def test_i18n_english_default():
    from cortex import i18n

    # outside a Streamlit session the language is CORTEX_LANG, English unless set
    if i18n.DEFAULT == "en":
        assert i18n.T("Subject", "Katılımcı") == "Subject"
        assert data.CLASS_TR["left_hand"] == "Left hand"
        assert f"{i18n.Bi('fold 0', 'kat 0')}" == "fold 0"
        assert robot.stop_action()[1].startswith("Stop")
    d = i18n.BiDict(a=("one", "bir"))
    assert d["a"] == d.get("a") == i18n.T("one", "bir") and d.get("x") is None
    tracks = worldmodel.research_tracks()
    assert tracks and set(tracks[0]) == {"name", "goal", "status", "ready", "next"}


def test_universal_brain_embedding():
    from cortex import ub

    raw = data.read_raw(1, 4)
    tok = ub.embed_raw(raw, [0.0, 4.2], 4.0)
    # hidden size depends on the released size (base 768, tiny 192, ...)
    assert tok.shape[:3] == (2, 64, 8) and tok.shape[3] >= 64 and np.isfinite(tok).all()
    import torch

    # loading the frozen encoder must not switch off autograd for later EEGNet / SNN training
    assert torch.is_grad_enabled()
    w = torch.ones(1, requires_grad=True)
    (w * 2).sum().backward()
    assert w.grad is not None


if __name__ == "__main__":
    failed = 0
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    if "--fast" in sys.argv:
        tests = [t for t in tests if t[0] != "test_universal_brain_embedding"]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
