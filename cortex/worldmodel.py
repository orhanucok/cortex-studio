"""World-model research infrastructure.

Interfaces that future NeuroJEPA / DINO-WM / physical-planning work plugs into, plus one
small, fully working reference pipeline on a SYNTHETIC environment:

    PointMass2D (synthetic physics) -> random rollouts -> LinearDynamics (learned world
    model, ridge regression in state space) -> CEM planner (model-predictive control)

A brain-conditioned goal (``goal_from_decoder``) maps a REAL decoder prediction to a
target, which is how EEG-conditioned planning (NeuroReward / NeuroJEPA) will attach.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class WorldModel(Protocol):
    def encode(self, obs: np.ndarray) -> np.ndarray: ...
    def predict(self, z: np.ndarray, action: np.ndarray) -> np.ndarray: ...


class Planner(Protocol):
    def plan(self, model: WorldModel, z0: np.ndarray, goal: np.ndarray) -> np.ndarray: ...


class Environment(Protocol):
    def reset(self, seed: int | None = None) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> np.ndarray: ...


@dataclass
class PointMass2D:
    """SYNTHETIC: a puck with velocity damping on a 2D table; state (x, y, vx, vy)."""

    dt: float = 0.1
    damping: float = 0.15
    max_force: float = 1.0
    bound: float = 2.0
    state: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.state = np.concatenate([rng.uniform(-1, 1, 2), np.zeros(2)])
        return self.state.copy()

    def step(self, action):
        a = np.clip(action, -self.max_force, self.max_force)
        x, v = self.state[:2], self.state[2:]
        v = v * (1 - self.damping) + a * self.dt
        x = np.clip(x + v * self.dt, -self.bound, self.bound)
        self.state = np.concatenate([x, v])
        return self.state.copy()


class LinearDynamics:
    """Learned world model z' = A z + B a + c (identity encoder), fit by ridge regression."""

    def __init__(self, ridge: float = 1e-3):
        self.ridge = ridge

    def encode(self, obs):
        return np.asarray(obs, float)

    def fit(self, S, A, S_next):
        Xd = np.hstack([S, A, np.ones((len(S), 1))])
        W = np.linalg.solve(Xd.T @ Xd + self.ridge * np.eye(Xd.shape[1]), Xd.T @ S_next)
        self.W = W
        pred = Xd @ W
        self.r2 = 1 - ((S_next - pred) ** 2).sum() / ((S_next - S_next.mean(0)) ** 2).sum()
        return self

    def predict(self, z, action):
        z, action = np.atleast_2d(z), np.atleast_2d(action)
        return np.hstack([z, action, np.ones((len(z), 1))]) @ self.W


def collect_rollouts(env, n_episodes=40, horizon=50, seed=0):
    rng = np.random.default_rng(seed)
    S, A, S2 = [], [], []
    for ep in range(n_episodes):
        s = env.reset(seed + ep)
        for _ in range(horizon):
            a = rng.uniform(-1, 1, 2)
            s2 = env.step(a)
            S.append(s), A.append(a), S2.append(s2)
            s = s2
    return np.array(S), np.array(A), np.array(S2)


@dataclass
class CEMPlanner:
    horizon: int = 12
    samples: int = 256
    elites: int = 24
    iters: int = 4
    seed: int = 0

    def plan(self, model, z0, goal):
        rng = np.random.default_rng(self.seed)
        mu = np.zeros((self.horizon, 2))
        sd = np.ones((self.horizon, 2)) * 0.7
        for _ in range(self.iters):
            acts = np.clip(mu + sd * rng.standard_normal((self.samples, self.horizon, 2)), -1, 1)
            z = np.repeat(np.atleast_2d(z0), self.samples, 0)
            cost = np.zeros(self.samples)
            for t in range(self.horizon):
                z = model.predict(z, acts[:, t])
                cost += np.sum((z[:, :2] - goal) ** 2, 1) + 0.01 * np.sum(acts[:, t] ** 2, 1)
            elite = acts[np.argsort(cost)[: self.elites]]
            mu, sd = elite.mean(0), elite.std(0) + 1e-3
        return mu


def run_mpc(env, model, planner, goal, steps=60, seed=0):
    s = env.reset(seed)
    traj = [s.copy()]
    for _ in range(steps):
        a = planner.plan(model, model.encode(s), goal)[0]
        s = env.step(a)
        traj.append(s.copy())
    return np.array(traj)


GOALS = {0: np.array([-1.5, 0.0]), 1: np.array([1.5, 0.0]), 2: np.array([0.0, 1.5]), 3: np.array([0.0, -1.5])}


def goal_from_decoder(class_index: int) -> np.ndarray:
    """Map a decoded motor-imagery class (left, right, hands, feet) to a planning goal."""
    return GOALS[int(class_index)]


_TRACKS = [  # name, (goal, status, ready, next) as (english, turkish) pairs
    ("BrainRobust",
     ("Performance with 4/8/16/32/64 electrodes; robustness to noise and missing channels",
      "4/8/16/32/64 elektrotla başarım; gürültü ve eksik kanal dayanıklılığı"),
     ("Infrastructure ready", "Altyapı hazır"),
     ("cortex.channels (subsets), embed.py --channels, scripts/run_robust.py",
      "cortex.channels (alt kümeler), embed.py --channels, scripts/run_robust.py"),
     ("Channel-count curve on all subjects; noise injection at the raw-signal level",
      "Tüm katılımcılarda kanal sayısı eğrisi; gürültü enjeksiyonu (ham sinyal düzeyinde)")),
    ("NeuroDistill",
     ("Distilling Universal Brain into SNNs of 32-512 neurons", "Universal Brain'den 32–512 nöronlu SNN'lere bilgi damıtma"),
     ("Prototype works", "Prototip çalışıyor"),
     ("cortex.snn.distill (snnTorch), Neuromorphic Lab", "cortex.snn.distill (snnTorch), Neuromorphic Lab"),
     ("Time-stepped token input, synaptic-operation/energy model, quantization for Loihi/FPGA",
      "Zaman-adımlı token girişi, sinaptik işlem/enerji modeli, Loihi/FPGA hedefli niceleme")),
    ("NeuroAudit",
     ("Comparing biological and artificial representations", "Biyolojik ve yapay temsil karşılaştırması"),
     ("Initial analyses", "Başlangıç analizleri"),
     ("UB Lab: RSA, per-channel decodability, silhouette", "UB Lab: RSA, kanal başına çözülebilirlik, siluet"),
     ("Layer-wise CKA/RSA (intermediate encoder layers), alignment with ERD topography",
      "CKA/RSA katman bazında (encoder ara katmanları), ERD topografisi ile hizalama")),
    ("NeuroReward",
     ("Robot learning from the brain's error signals (ErrP)", "İnsan beynindeki hata sinyallerinden (ErrP) robot öğrenmesi"),
     ("Planned", "Planlandı"),
     ("Robot simulation, replay/live separation", "Robot simülasyonu, replay/canlı ayrımı"),
     ("An ErrP dataset (e.g. BNCI Monitoring ErrP) is needed; not downloaded yet",
      "ErrP veri seti (ör. BNCI Monitoring ErrP) indirilmeli — henüz indirilmedi")),
    ("NeuroJEPA",
     ("Physical world models informed by brain data", "Beyin verisinden yararlanan fiziksel dünya modelleri"),
     ("Interfaces ready", "Arayüzler hazır"),
     ("WorldModel/Planner protocols, LinearDynamics + CEM baseline", "WorldModel/Planner protokolleri, LinearDynamics + CEM referans hattı"),
     ("Latent JEPA encoder; UB embeddings as a conditioning signal", "Latent JEPA kodlayıcı; UB embedding'lerini koşullama sinyali olarak kullanma")),
    ("DINO-WM",
     ("World model and planning on pretrained visual features", "Önceden eğitilmiş görsel özelliklerle dünya modeli ve planlama"),
     ("Planned", "Planlandı"),
     ("Planner interface", "Planner arayüzü"),
     ("DINOv2 weights and an image-based environment (needs a download)", "DINOv2 ağırlıkları ve görüntü tabanlı ortam (indirme gerektirir)")),
    ("NeuroBudget",
     ("Adaptive compute and planning budget", "Adaptif hesaplama ve planlama bütçesi"),
     ("Planned", "Planlandı"),
     ("Latency measurements (decoder + encoder), CEM iteration parameters", "Gecikme ölçümleri (decoder + encoder), CEM iterasyon parametreleri"),
     ("Early exit (number of channel/time patches) vs accuracy curve", "Erken çıkış (kanal/zaman yaması sayısı) vs doğruluk eğrisi")),
    ("MicroCortex",
     ("Neuromorphic world model and FPGA prototype", "Nöromorfik dünya modeli ve FPGA prototipi"),
     ("Planned", "Planlandı"),
     ("LIF simulator, SNN distillation, synaptic event counter", "LIF simülatörü, SNN damıtma, sinaptik olay sayacı"),
     ("Fixed-point LIF, HLS/Verilog export", "Sabit noktalı LIF, HLS/Verilog dışa aktarımı")),
]


def research_tracks() -> list[dict]:
    """The research tracks in the current UI language."""
    from .i18n import T

    return [dict(name=n, goal=T(*g), status=T(*s), ready=T(*r), next=T(*x)) for n, g, s, r, x in _TRACKS]
