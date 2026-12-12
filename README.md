<div align="center">

# Cortex Studio

**An open research workbench for brain foundation models.**
Run Meta's [Universal Brain](https://github.com/facebookresearch/universal-brain) on real EEG, compare it with classical decoders under leakage-controlled splits, and embed your own recordings, all from one local app.

[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![Model weights: CC BY-NC 4.0](https://img.shields.io/badge/model%20weights-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/orhanucok/cortex-studio/blob/main/notebooks/quickstart.ipynb)

[Türkçe README](README_TR.md) · [Research log](RESEARCH_LOG.md) · [Quickstart notebook](notebooks/quickstart.ipynb)

</div>

> **Unofficial.** Cortex Studio is an independent project, not affiliated with or endorsed by Meta.
> It does not ship the model: you download the Universal Brain weights yourself, under their
> **CC BY-NC 4.0** licence (non-commercial use only). Not for clinical use.

## Does a brain foundation model beat a small CNN at motor imagery?

On a 10-subject pilot with PhysioNet EEGMMIDB, **out of the box, no**. With frozen Universal Brain Base embeddings and a linear or MLP read-out, cross-subject decoding of imagined movements is at or near chance for left vs right hand and only slightly above chance for 4 classes. A 2.2k-parameter EEGNet trained from scratch reaches 0.76 on left vs right hand. On both hands vs both feet, all models land between 0.49 and 0.57, within each other's fold-to-fold spread:

![Cross-subject results](docs/img/pilot_results.png)

What the studio found along the way (details and caveats in the [research log](RESEARCH_LOG.md)):

- **The embeddings cluster by person, not by movement.** Rest alignment, which subtracts each subject's resting-state embedding, helps a little (4-class 0.30 → 0.33).
- **Part of EEGNet's left/right score is eye movement.** With the frontal channels removed it drops from 0.76 to 0.67; CSP and the Universal Brain decoders do not change.
- **The UB numbers are an optimistic bound.** EEGMMIDB is in Universal Brain's pretraining corpus (without the motor labels). The studio flags this on every page that uses it.
- Every split is checked for leakage: 122 of 122 automatic checks pass (no subject, trial or run in two sets).

This is a pilot (10 subjects, CPU), not a benchmark. The full 105-subject run is one command away: see [Reproduce](#reproduce).

## What's inside

| Module | What it does | Data |
|---|---|---|
| **Your EEG** | Upload an EDF, BDF, FIF, GDF or SET file. Channels are matched to 10-05 positions, then you get Universal Brain embeddings, PCA, a similarity map, a permutation-tested annotation check and `.npz`/`.csv` export | your file |
| EEG Explorer | 64-channel viewer, filters, PSD, band power, events | real |
| Brain Atlas | 10-05 montage, ERD/ERS topographies, 3D electrodes | real |
| Universal Brain Lab | Live embeddings, token heatmaps, PCA/UMAP, per-channel separability, RSA | real |
| Motor Decoder | CSP+LDA, EEGNet, UB+LogReg, UB+MLP; cross-subject and within-subject; confusion matrices | real |
| Robot Simulation | A virtual robot driven by real decoder probabilities; it stops when confidence is low | real predictions, synthetic physics |
| Research Lab | Statistics, leakage audit, BrainRobust (4 to 64 electrodes), EOG control | real |
| Neuromorphic Lab | LIF networks, spike encoding of real EEG, distillation of UB into a spiking net (snnTorch) | synthetic neurons, real embeddings |
| Paper Lab | Publication figures (SVG/PDF/PNG), LaTeX tables, CSV/JSON | real |
| World Model Lab | Planner interfaces and a toy environment driven by EEG predictions | synthetic |

Anything simulated carries an orange **SYNTHETIC** badge in the app.

<p align="center">
  <img src="docs/img/eeg_explorer.jpg" width="49%" alt="EEG Explorer">
  <img src="docs/img/motor_decoder.jpg" width="49%" alt="Motor Decoder with the pretraining-overlap warning">
</p>

The interface is in English by default. A Turkish UI is one click away: the **EN / TR** switch in the sidebar, `?lang=tr` in the URL, or `CORTEX_LANG=tr` in the environment.

## Install

You need Python 3.12+, [git](https://git-scm.com/downloads) (pip fetches `universal-brain` from GitHub) and about 1 GB of disk space (model 0.5 GB, 10 subjects 0.2 GB).

```bash
git clone https://github.com/orhanucok/cortex-studio
cd cortex-studio
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .                  # installs universal-brain from Meta's GitHub too
python -m cortex setup            # model (asks you to accept CC BY-NC 4.0) + 10 EEGMMIDB subjects
python -m cortex doctor           # checks everything and embeds one real window
python -m cortex studio           # opens http://localhost:8501
```

Or double-click `run_studio.bat` (Windows) or run `./run_studio.sh` (macOS/Linux).

**GPU:** install the PyTorch CUDA build for your driver from [pytorch.org](https://pytorch.org/get-started/locally/) *before* `pip install -e .`. RTX 50-series (Blackwell) cards need CUDA 12.8 or newer and a driver that supports it. To check the GPU and compare its output with the CPU on real EEG, run `python scripts/check_gpu.py`. Everything also runs on the CPU, more slowly.

### Options

```bash
python -m cortex setup --all                # all 109 subjects (~1.9 GB)
python -m cortex setup --model tiny         # smaller released size (200 MB), faster on CPU
python -m cortex setup --skip-model         # use the Hub cache on first use instead
python -m cortex embed my_recording.edf     # embeddings to my_recording.ub.npz
```

Settings live in `cortex.toml`, written by `setup`. Environment variables override it: `CORTEX_MODEL` takes a local folder or `xtiny|tiny|small|base`, `CORTEX_EEGMMIDB` a dataset folder, and `CORTEX_DEVICE` forces `cpu` or `cuda`.

## Use it from Python

```python
from cortex import userdata

prep = userdata.prepare(userdata.read_file("my_recording.edf"))   # 10-05 positions
res = userdata.embed(prep, window=4.0, step=4.0)                  # Universal Brain
res["glob"].shape        # (n_windows, 768): one vector per window
res["chan"].shape        # (n_windows, n_channels, 768)
userdata.blocked_decoding(res["glob"], res["labels"])             # annotation check with a permutation test
```

## Reproduce

```bash
python scripts/embed.py --n 10              # cache embeddings (10 subjects)
python scripts/run_pilot.py                 # the pilot above: 4 decoders x 3 tasks x 2 schemes
python scripts/run_pilot.py --all --schemes cross   # all 105 eligible subjects
python scripts/run_robust.py --n 10         # BrainRobust electrode curve + EOG control
python scripts/make_readme_figures.py       # regenerate the figure above
python tests/test_core.py                   # tests
```

**Design:** imagery runs R04/R08/R12 (left vs right hand) and R06/R10/R14 (both hands vs both feet). Each window is 4.0 s from the cue, and T0 rest is never given a motor label. Cross-subject evaluation uses 5 folds with disjoint train, validation and test subjects; within-subject evaluation rotates run pairs, so a run is never split. Hyperparameters are chosen on validation data only. Four recordings with known problems (S088, S092, S100, S104) are excluded, which leaves 105 eligible subjects.

## Roadmap

- [x] Phase 1: installable package, `setup`/`doctor`/`embed` CLI, your-own-EEG module
- [x] English UI (Turkish kept as an option)
- [ ] Multi-dataset benchmark through MOABB, with a public results table
- [ ] Full 105-subject run on GPU
- [ ] Live EEG (LSL / BrainFlow: OpenBCI, Muse) driving the robot
- [ ] Other EEG foundation models behind the same interface

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence and citation

The Cortex Studio code is under [Apache-2.0](LICENSE). The Universal Brain code is MIT, but its **weights are CC BY-NC 4.0**, so commercial use of the model is not allowed. EEGMMIDB is under ODC-By 1.0. See [NOTICE](NOTICE) for citations. If you use the model, cite the Universal Brain paper (Banville et al., 2026). If you use EEGMMIDB, cite Schalk et al. (2004) and Goldberger et al. (2000).
