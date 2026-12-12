"""Hardware and environment status (read-only)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess

import psutil

from . import paths


def gpu_status() -> dict:
    """NVIDIA driver view (nvidia-smi) and PyTorch's CUDA view, reported separately."""
    out = dict(driver_ok=False)
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            q = "name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu"
            res = subprocess.run([exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10)
            name, drv, mt, mu, util, temp = [v.strip() for v in res.stdout.strip().splitlines()[0].split(",")]
            head = subprocess.run([exe], capture_output=True, text=True, timeout=10).stdout
            cuda = head.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in head else "?"
            out.update(driver_ok=True, name=name, driver=drv, driver_cuda=cuda, mem_total_mb=float(mt),
                       mem_used_mb=float(mu), util=float(util), temp_c=float(temp))
        except Exception as exc:  # pragma: no cover
            out["error"] = str(exc)
    try:
        import torch

        out.update(torch=torch.__version__, torch_cuda_build=torch.version.cuda,
                   torch_cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            out["torch_device"] = torch.cuda.get_device_name(0)
            out["capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            out["arch_list"] = torch.cuda.get_arch_list()
            x = torch.randn(1024, 1024, device="cuda")
            out["cuda_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    except Exception as exc:  # pragma: no cover
        out["torch_error"] = str(exc)
    return out


def ram_status() -> dict:
    vm = psutil.virtual_memory()
    return dict(total_gb=vm.total / 2**30, used_gb=vm.used / 2**30, percent=vm.percent,
                cpu_count=psutil.cpu_count(logical=True), cpu_percent=psutil.cpu_percent(interval=0.2))


def model_status() -> dict:
    local = paths.MODEL_IS_LOCAL
    cfg = json.loads(paths.MODEL_CONFIG.read_text()) if local and paths.MODEL_CONFIG.is_file() else {}
    ck = cfg.get("checkpoint", {})
    weights = paths.MODEL_WEIGHTS if local else None
    return dict(
        model=str(paths.MODEL),
        local=local,
        label=paths.MODEL_LABEL,
        weights_present=bool(weights and weights.is_file()),
        weights_mb=weights.stat().st_size / 1e6 if weights and weights.is_file() else 0,
        n_parameters=ck.get("n_parameters"),
        by_module=ck.get("n_parameters_by_module", {}),
        global_step=ck.get("global_step"),
        source_present=importlib.util.find_spec("universal_brain") is not None,
    )


def dir_size_mb(folder) -> float:
    if not folder.is_dir():
        return 0.0
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2**20
