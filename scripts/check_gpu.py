"""Verify that PyTorch really runs on the NVIDIA GPU and time Universal Brain on CPU vs GPU.

Usage (from CortexStudio):  ..\\.venv\\Scripts\\python.exe scripts\\check_gpu.py
Exit code 0 = CUDA verified, 1 = not available (prints why).
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cortex import system  # noqa: E402

info = system.gpu_status()
print(f"GPU (nvidia-smi): {info.get('name')} · sürücü {info.get('driver')} · sürücü CUDA {info.get('driver_cuda')}")
print(f"PyTorch: {torch.__version__} · CUDA derlemesi {torch.version.cuda} · mimariler {torch.cuda.get_arch_list()}")
if not torch.cuda.is_available():
    try:
        torch.cuda.init()
    except Exception as exc:
        print(f"CUDA KULLANILAMIYOR: {exc}")
    if torch.version.cuda:
        print(f"→ PyTorch CUDA {torch.version.cuda} için derlenmiş; NVIDIA sürücüsünü güncelleyin (R595 veya üstü).")
    sys.exit(1)

cap = torch.cuda.get_device_capability(0)
print(f"CUDA DOĞRULANDI: {torch.cuda.get_device_name(0)} · compute {cap[0]}.{cap[1]}")

# 1) numerical check: GPU matmul equals CPU matmul
a = torch.randn(2048, 2048, generator=torch.Generator().manual_seed(0))
ref = a @ a
gpu = (a.cuda() @ a.cuda()).cpu()
print(f"matmul GPU vs CPU maks. göreli fark: {((gpu - ref).abs().max() / ref.abs().max()).item():.2e}")

# 2) Universal Brain: same real EEG windows on CPU and GPU
from cortex import data, ub  # noqa: E402

raw = data.read_raw(1, 4)
starts = [0.0, 4.2, 8.4, 12.6]
times, toks = {}, {}
for dev in ("cpu", "cuda"):
    os.environ["CORTEX_DEVICE"] = dev
    ub._model = None  # reload on the requested device
    ub.embed_raw(raw, starts[:1])  # warm-up
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    toks[dev] = ub.embed_raw(raw, starts)
    if dev == "cuda":
        torch.cuda.synchronize()
    times[dev] = (time.perf_counter() - t) / len(starts)
diff = np.abs(toks["cpu"] - toks["cuda"]).max() / np.abs(toks["cpu"]).max()
cos = float((toks["cpu"].ravel() @ toks["cuda"].ravel()) / (np.linalg.norm(toks["cpu"]) * np.linalg.norm(toks["cuda"])))
print(f"UB embedding (S001 R04, 4 pencere, processor dahil): CPU {times['cpu'] * 1000:.0f} ms/pencere · "
      f"GPU {times['cuda'] * 1000:.0f} ms/pencere")
print(f"UB CPU vs GPU: maks. göreli fark {diff:.2e} · kosinüs benzerliği {cos:.6f}")
print(f"GPU belleği (tepe): {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
