"""Decoders compared in the motor-imagery experiment.

All decoders expose ``fit(X, y, X_val=None, y_val=None)``, ``predict_proba(X)``,
``predict(X)``, a ``feature`` attribute naming the input they read ("mu_beta",
"broad" epochs or "ub_glob" embeddings) and ``params`` for reporting.
Hyper-parameters are chosen on validation data only; the test set is never seen here.
"""

from __future__ import annotations

import copy
import time

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES = ("CSP+LDA", "EEGNet", "UB+LogReg", "UB+MLP", "UB+LogReg (RA)")

try:  # keep experiment logs readable
    import mne

    mne.set_log_level("WARNING")
except ImportError:  # pragma: no cover
    pass


class _Base:
    feature = ""
    name = ""

    def __init__(self):
        self.classes_ = None
        self.params: dict = {}

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _SklearnGrid(_Base):
    """Grid search on a validation set, then refit on train + validation."""

    grid: list[dict] = []

    def make(self, **kw):
        raise NotImplementedError

    def fit(self, X, y, X_val=None, y_val=None, inner=None):
        best, best_score = self.grid[0], -1.0
        if len(self.grid) > 1:
            splits = inner or ([(X, y, X_val, y_val)] if X_val is not None else [])
            for params in self.grid:
                scores = []
                for Xtr, ytr, Xva, yva in splits:
                    m = self.make(**params).fit(Xtr, ytr)
                    scores.append(balanced_accuracy_score(yva, m.predict(Xva)))
                score = float(np.mean(scores)) if scores else 0.0
                if score > best_score:
                    best, best_score = params, score
        Xall = X if X_val is None else np.concatenate([X, X_val])
        yall = y if y_val is None else np.concatenate([y, y_val])
        self.model = self.make(**best).fit(Xall, yall)
        self.classes_ = self.model.classes_
        self.params = dict(best, val_bal_acc=round(best_score, 4))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class CSPLDA(_SklearnGrid):
    name, feature = "CSP+LDA", "mu_beta"
    grid = [{"n_components": k} for k in (4, 6, 8)]

    def make(self, n_components):
        from mne.decoding import CSP

        return make_pipeline(
            CSP(n_components=n_components, reg="ledoit_wolf", log=True, norm_trace=False),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )


class UBLogReg(_SklearnGrid):
    name, feature = "UB+LogReg", "ub_glob"
    grid = [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]

    def make(self, C):
        # scikit-learn 1.10: alpha = 1 / C (C is deprecated); grid reported as C
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0 / C, max_iter=5000))


class UBMLP(_SklearnGrid):
    name, feature = "UB+MLP", "ub_glob"
    grid = [{"alpha": a, "hidden": 256} for a in (0.1, 1.0, 10.0)]

    def make(self, alpha, hidden):
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(hidden,), alpha=alpha, max_iter=200, early_stopping=True,
                          validation_fraction=0.15, n_iter_no_change=15, learning_rate_init=1e-3,
                          random_state=0),
        )


class UBLogRegRA(UBLogReg):
    """UB+LogReg on rest-aligned embeddings: each participant's mean embedding of their
    separate eyes-open baseline run (R01, unlabelled, no test-run data) is subtracted."""

    name, feature = "UB+LogReg (RA)", "ub_glob_ra"


class EEGNetDecoder(_Base):
    """braindecode's EEGNet (v4), trained from scratch on 1-40 Hz epochs decimated to 80 Hz
    (kernel 32 samples = 0.4 s, as the original 64 @ 128 Hz scale). Early stopping on
    validation balanced accuracy; the best-validation weights are kept (no refit)."""

    name, feature = "EEGNet", "broad"
    decim = 2

    def __init__(self, max_epochs=100, patience=20, batch_size=32, lr=1e-3, seed=0):
        super().__init__()
        self.max_epochs, self.patience = max_epochs, patience
        self.batch_size, self.lr, self.seed = batch_size, lr, seed

    def _net(self, n_chans, n_times, n_out):
        import torch
        from braindecode.models import EEGNet

        torch.manual_seed(self.seed)
        return EEGNet(n_chans=n_chans, n_outputs=n_out, n_times=n_times, kernel_length=32)

    def _scale(self, X):
        return (X[..., :: self.decim] / self.scale_).astype(np.float32)

    def _train(self, X, y, epochs, X_val=None, y_val=None):
        import torch

        with torch.enable_grad():
            return self._train_loop(X, y, epochs, X_val, y_val)

    def _train_loop(self, X, y, epochs, X_val=None, y_val=None):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        Xs = self._scale(X)
        net = self._net(Xs.shape[1], Xs.shape[2], len(self.classes_)).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
        yi = np.searchsorted(self.classes_, y)
        Xt = torch.from_numpy(Xs).to(device)
        yt = torch.from_numpy(yi).long().to(device)
        g = torch.Generator().manual_seed(self.seed)
        best = (-1.0, 0, None)
        history = []
        for epoch in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(perm), self.batch_size):
                idx = perm[i : i + self.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(net(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
            if X_val is not None:
                self.net_ = net
                score = balanced_accuracy_score(y_val, self.predict(X_val))
                history.append(score)
                if score > best[0]:
                    best = (score, epoch, copy.deepcopy(net.state_dict()))
                elif epoch - best[1] >= self.patience:
                    break
        self.net_ = net
        return best, history

    def fit(self, X, y, X_val=None, y_val=None, inner=None):
        self.classes_ = np.unique(np.concatenate([y, y_val]) if y_val is not None else y)
        self.scale_ = float(np.std(X)) or 1.0  # one scalar from training data
        if X_val is None:
            self._train(X, y, self.max_epochs // 2)
            self.params = dict(epochs=self.max_epochs // 2)
            return self
        (score, best_epoch, state), history = self._train(X, y, self.max_epochs, X_val, y_val)
        if state is not None:
            self.net_.load_state_dict(state)
        self.params = dict(best_epoch=best_epoch, epochs_run=len(history), val_bal_acc=round(score, 4))
        return self

    def predict_proba(self, X):
        import torch

        self.net_.eval()
        device = next(self.net_.parameters()).device
        out = []
        with torch.inference_mode():
            for i in range(0, len(X), 256):
                xb = torch.from_numpy(self._scale(X[i : i + 256])).to(device)
                out.append(torch.softmax(self.net_(xb), dim=1).cpu().numpy())
        return np.concatenate(out)

    def __getstate__(self):  # picklable: weights on CPU
        state = dict(self.__dict__)
        if "net_" in state:
            state["state_dict_"] = {k: v.cpu() for k, v in self.net_.state_dict().items()}
            state["arch_"] = (self.net_.n_chans, self.net_.n_times)
            del state["net_"]
        return state

    def __setstate__(self, state):
        sd = state.pop("state_dict_", None)
        arch = state.pop("arch_", None)
        self.__dict__.update(state)
        if sd is not None:
            self.net_ = self._net(arch[0], arch[1], len(self.classes_))
            self.net_.load_state_dict(sd)
            self.net_.eval()


def tag(name: str) -> str:
    """File-name-safe model tag: 'UB+LogReg (RA)' -> 'UB_LogReg_RA'."""
    return name.replace("+", "_").replace(" (", "_").replace(")", "").replace(" ", "_")


def make(name: str):
    return {"CSP+LDA": CSPLDA, "EEGNet": EEGNetDecoder, "UB+LogReg": UBLogReg, "UB+MLP": UBMLP,
            "UB+LogReg (RA)": UBLogRegRA}[name]()


def latency_ms(model, X, repeats: int = 30) -> float:
    """Median single-trial (batch 1) prediction latency of the decoder alone."""
    times = []
    for i in range(repeats):
        x = X[i % len(X)][None]
        t = time.perf_counter()
        model.predict_proba(x)
        times.append(time.perf_counter() - t)
    return float(np.median(times) * 1e3)
