"""Neuromorphic tools.

1. ``simulate_lif``: leaky integrate-and-fire network with exponential synapses
   (SYNTHETIC simulation — neurons are model neurons, not recordings).
2. ``delta_encode``: spike encoding of a REAL EEG trace (delta modulation), usable as
   input to the LIF network.
3. ``distill``: NeuroDistill prototype — a small spiking network (snnTorch, 32-512 hidden
   LIF neurons) trained on REAL Universal Brain embeddings with knowledge distillation
   from the UB+MLP teacher, evaluated on held-out participants.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class LIFParams:
    tau_m: float = 20.0  # ms
    tau_syn: float = 5.0  # ms
    v_rest: float = -65.0  # mV
    v_reset: float = -70.0
    v_th: float = -50.0
    r_m: float = 10.0  # MOhm
    t_ref: float = 2.0  # ms
    dt: float = 0.1  # ms


def simulate_lif(n_exc=80, n_inh=20, t_ms=500.0, input_rate_hz=15.0, n_inputs=100, w_in=1.2, w_exc=0.6,
                 w_inh=-2.5, p_conn=0.1, i_bias=0.0, p: LIFParams = LIFParams(), seed=0, input_spikes=None):
    """Sparse E/I network of LIF neurons driven by Poisson inputs (or given input spikes).

    Synaptic current I_syn decays with tau_syn and jumps by the weight (nA) at each
    presynaptic spike; tau_m dV/dt = -(V - V_rest) + R_m (I_syn + I_bias)."""
    rng = np.random.default_rng(seed)
    n = n_exc + n_inh
    steps = int(t_ms / p.dt)
    if input_spikes is None:
        input_spikes = rng.random((steps, n_inputs)) < input_rate_hz * p.dt * 1e-3
    else:
        n_inputs = input_spikes.shape[1]
        steps = min(steps, len(input_spikes))
    W_in = (rng.random((n_inputs, n)) < 0.2) * w_in
    W = (rng.random((n, n)) < p_conn).astype(float)
    np.fill_diagonal(W, 0)
    W[:n_exc] *= w_exc
    W[n_exc:] *= w_inh
    v = np.full(n, p.v_rest) + rng.normal(0, 2, n)
    i_syn = np.zeros(n)
    ref = np.zeros(n)
    spikes = np.zeros((steps, n), bool)
    v_trace = np.zeros((steps, min(n, 8)))
    i_trace = np.zeros((steps, min(n, 8)))
    decay = np.exp(-p.dt / p.tau_syn)
    last = np.zeros(n, bool)
    for t in range(steps):
        i_syn = i_syn * decay + input_spikes[t] @ W_in + last @ W
        dv = (-(v - p.v_rest) + p.r_m * (i_syn + i_bias)) / p.tau_m * p.dt
        v = np.where(ref > 0, p.v_reset, v + dv)
        ref = np.maximum(ref - p.dt, 0)
        fired = v >= p.v_th
        v[fired] = p.v_reset
        ref[fired] = p.t_ref
        spikes[t] = fired
        last = fired
        v_trace[t] = np.where(fired[:8], 0.0, v[:8])  # draw spikes as peaks at 0 mV
        i_trace[t] = i_syn[:8]
    rates = spikes.sum(0) / (steps * p.dt * 1e-3)
    return dict(spikes=spikes, v=v_trace, i_syn=i_trace, input=input_spikes[:steps], dt=p.dt, n_exc=n_exc,
                rates=rates, synaptic_events=int(spikes.sum() * p_conn * n + input_spikes[:steps].sum() * 0.2 * n))


def delta_encode(x: np.ndarray, threshold: float):
    """Delta modulation: an UP (DOWN) spike each time the signal rises (falls) by
    ``threshold`` since the last spike. x: (channels, samples). Returns (samples, 2*channels)."""
    x = np.atleast_2d(x)
    ref = x[:, 0].copy()
    out = np.zeros((x.shape[1], 2 * x.shape[0]), bool)
    for t in range(1, x.shape[1]):
        up = x[:, t] - ref >= threshold
        down = ref - x[:, t] >= threshold
        ref = np.where(up | down, x[:, t], ref)
        out[t, : x.shape[0]] = up
        out[t, x.shape[0]:] = down
    return out


def distill(X_tr, y_tr, teacher_tr, X_te, y_te, classes, hidden=128, steps=16, epochs=60, alpha=0.5,
            temperature=2.0, lr=2e-3, beta=0.9, seed=0, log=None):
    """Train a 2-layer spiking network (768 -> hidden LIF -> n_classes LIF) on UB
    embeddings. Inputs are injected as constant current for ``steps`` time steps; the
    class score is the output spike count. Loss = alpha * KD(teacher, T) + (1 - alpha) * CE."""
    import snntorch as snn
    import torch
    import torch.nn.functional as F
    from snntorch import surrogate

    torch.manual_seed(seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Xtr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    Xte = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    cls = np.asarray(classes)
    ytr = torch.tensor(np.searchsorted(cls, y_tr))
    yte = np.searchsorted(cls, y_te)
    T = torch.tensor(teacher_tr, dtype=torch.float32)
    grad = surrogate.fast_sigmoid(slope=25)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(Xtr.shape[1], hidden)
            self.lif1 = snn.Leaky(beta=beta, spike_grad=grad)
            self.fc2 = torch.nn.Linear(hidden, len(cls))
            self.lif2 = snn.Leaky(beta=beta, spike_grad=grad)

        def forward(self, x):
            m1, m2 = self.lif1.init_leaky(), self.lif2.init_leaky()
            cur1 = self.fc1(x)
            out, hid = 0, 0
            for _ in range(steps):
                s1, m1 = self.lif1(cur1, m1)
                s2, m2 = self.lif2(self.fc2(s1), m2)
                out = out + s2
                hid = hid + s1
            return out, hid

    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    t0 = time.perf_counter()
    history = []
    with torch.enable_grad():
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(perm), 64):
                idx = perm[i : i + 64]
                counts, _ = net(Xtr[idx])
                logits = counts / steps * 10
                ce = F.cross_entropy(logits, ytr[idx])
                kd = F.kl_div(F.log_softmax(logits / temperature, 1), T[idx], reduction="batchmean") * temperature**2
                loss = alpha * kd + (1 - alpha) * ce
                opt.zero_grad()
                loss.backward()
                opt.step()
            if log and (ep + 1) % 10 == 0:
                log(ep + 1, float(loss))
            history.append(float(loss))
    train_s = time.perf_counter() - t0
    net.eval()
    with torch.no_grad():
        counts, hid = net(Xte)
        t = time.perf_counter()
        net(Xte[:1])
        lat = (time.perf_counter() - t) * 1e3
    pred = counts.argmax(1).numpy()
    hidden_spikes = float(hid.sum(1).mean())
    return dict(
        y_pred=cls[pred], accuracy=float((pred == yte).mean()),
        hidden=hidden, steps=steps, params=int(sum(p.numel() for p in net.parameters())),
        hidden_spikes_per_trial=hidden_spikes,
        hidden_spike_rate=hidden_spikes / (hidden * steps),
        # synaptic operations (event-driven): every hidden spike drives n_classes synapses,
        # plus the dense input layer evaluated once (constant current)
        synops_per_trial=hidden_spikes * len(cls), dense_macs_input=Xtr.shape[1] * hidden,
        train_seconds=train_s, latency_ms=lat, loss_history=history,
    )
