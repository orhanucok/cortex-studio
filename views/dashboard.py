import pandas as pd
import streamlit as st

from cortex import data, experiment, paths, system, ub, ui
from cortex.i18n import T

ui.hero("Dashboard", T("Live status of the model, hardware, datasets and experiments.",
                       "Model, donanım, veri seti ve deneylerin anlık durumu."), [ui.REAL])


@st.cache_data(ttl=30, show_spinner=False)
def _gpu():
    return system.gpu_status()


@st.cache_data(show_spinner=T("Checking subject eligibility…", "Katılımcı uygunluğu kontrol ediliyor…"))
def _elig():
    return data.eligibility_table()


gpu, ram, model = _gpu(), system.ram_status(), system.model_status()
ready = ui.dataset_ready()
elig = _elig() if ready else pd.DataFrame(columns=["subject", "eligible", "reason", "sfreq", "n_task_trials"])

c = st.columns(4)
with c[0]:
    if model["local"]:
        ui.card("Universal Brain",
                T(f"{model['n_parameters'] / 1e6:.0f}M parameters", f"{model['n_parameters'] / 1e6:.0f}M parametre")
                if model["n_parameters"] else "—",
                T(f"local · model.safetensors {model['weights_mb']:.0f} MB · step {model['global_step']}",
                  f"yerel · model.safetensors {model['weights_mb']:.0f} MB · adım {model['global_step']}"))
    else:
        ui.card("Universal Brain", f"universal-brain-{model['model']}",
                T("Hugging Face Hub · downloaded on first use", "Hugging Face Hub · ilk kullanımda indirilir"))
with c[1]:
    if gpu.get("driver_ok"):
        ui.card(T("GPU (driver)", "GPU (sürücü)"), gpu["name"].replace("NVIDIA GeForce ", ""),
                f"{gpu['mem_used_mb']:.0f}/{gpu['mem_total_mb']:.0f} MB · {gpu['util']:.0f}% · {gpu['temp_c']:.0f}°C")
    else:
        ui.card("GPU", T("Not found", "Bulunamadı"), T("no nvidia-smi", "nvidia-smi yok"))
with c[2]:
    ok = gpu.get("torch_cuda_available")
    ui.card("PyTorch CUDA", T("Active", "Aktif") if ok else T("Off", "Kapalı"),
            f"torch {gpu.get('torch')} · CUDA build: {gpu.get('torch_cuda_build') or T('none (CPU)', 'yok (CPU)')}")
with c[3]:
    ui.card("RAM", f"{ram['used_gb']:.1f}/{ram['total_gb']:.1f} GB",
            T(f"{ram['cpu_count']} logical cores · CPU {ram['cpu_percent']:.0f}%",
              f"{ram['cpu_count']} mantıksal çekirdek · CPU %{ram['cpu_percent']:.0f}"))

if gpu.get("driver_ok") and not gpu.get("torch_cuda_available") and gpu.get("torch_cuda_build"):
    st.warning(T(
        f"**CUDA check: failed, the driver is too old.** PyTorch's CUDA {gpu['torch_cuda_build']} build "
        f"({gpu.get('torch')}) is installed, but NVIDIA driver {gpu.get('driver')} supports only CUDA "
        f"{gpu.get('driver_cuda')}. Install a current NVIDIA driver, then verify with `scripts/check_gpu.py`. "
        "Until then everything runs on the CPU.",
        f"**CUDA doğrulaması: başarısız — sürücü eski.** PyTorch CUDA {gpu['torch_cuda_build']} derlemesi "
        f"({gpu.get('torch')}) kurulu, fakat NVIDIA sürücüsü {gpu.get('driver')} yalnızca CUDA {gpu.get('driver_cuda')}'i "
        "destekliyor. NVIDIA'nın güncel sürücüsünü kurun, sonra `scripts/check_gpu.py` ile doğrulayın. "
        "O zamana kadar her şey CPU'da çalışır."))
elif gpu.get("driver_ok") and not gpu.get("torch_cuda_available"):
    st.warning(T(
        f"**CUDA check: failed.** The driver sees {gpu['name']} (CUDA {gpu.get('driver_cuda')}), but PyTorch in "
        f"this environment is a **CPU build** ({gpu.get('torch')}), so inference and training run on the CPU. "
        "Install the CUDA build of PyTorch for your driver (RTX 50 series / Blackwell: CUDA 12.8+); see the README.",
        f"**CUDA doğrulaması: başarısız.** Sürücü {gpu['name']} kartını görüyor (CUDA {gpu.get('driver_cuda')}), "
        f"fakat sanal ortamdaki PyTorch **CPU derlemesi** ({gpu.get('torch')}). Tüm çıkarım ve eğitim şu an CPU'da "
        "çalışıyor. Sürücünüze uygun CUDA derlemesini kurun (RTX 50 serisi / Blackwell: CUDA 12.8+); README'ye bakın."))
elif gpu.get("torch_cuda_available"):
    passed = gpu.get("cuda_matmul_ok")
    st.success(T(f"CUDA verified: {gpu.get('torch_device')} · compute {gpu.get('capability')} · "
                 f"matmul test {'passed' if passed else 'FAILED'}",
                 f"CUDA doğrulandı: {gpu.get('torch_device')} · compute {gpu.get('capability')} · "
                 f"matmul testi {'geçti' if passed else 'BAŞARISIZ'}"))

st.subheader(T("Datasets", "Veri setleri"))
if not ready:
    ui.setup_hint()
c = st.columns(4)
with c[0]:
    ui.card("PhysioNet EEGMMIDB", T(f"{len(elig)} subjects", f"{len(elig)} katılımcı"),
            T(f"{len(list(paths.EEGMMIDB_DIR.rglob('*.edf')))} EDF files", f"{len(list(paths.EEGMMIDB_DIR.rglob('*.edf')))} EDF dosyası"))
with c[1]:
    ui.card(T("Eligible subjects", "Uygun katılımcı"), f"{int(elig.eligible.astype(bool).sum())}",
            T("160 Hz · 64 channels · all 6 imagery runs", "160 Hz · 64 kanal · 6 hayal koşusu tam"))
with c[2]:
    ui.card("MNE Sample", T("Present", "Var") if paths.MNE_SAMPLE.is_dir() else T("Missing", "Yok"), str(paths.MNE_SAMPLE.name))
with c[3]:
    cached = ub.cached_subjects()
    ui.card(T("Embedding cache", "Embedding önbelleği"), T(f"{len(cached)} subjects", f"{len(cached)} katılımcı"),
            f"{system.dir_size_mb(paths.EMBED_CACHE):.0f} MB · cache/embeddings")

with st.expander(T("Excluded subjects and why", "Dışlanan katılımcılar ve nedenleri")):
    st.dataframe(elig[~elig.eligible.astype(bool)][["subject", "reason", "sfreq", "n_task_trials"]], hide_index=True)

st.subheader(T("Experiments", "Deneyler"))
runs = experiment.list_runs()
if not runs:
    st.info(T("No saved experiment yet. Run the pilot with `python scripts/run_pilot.py`.",
              "Henüz kayıtlı deney yok. `python scripts/run_pilot.py` ile pilot deneyi çalıştırın."))
else:
    rows = []
    for r in runs:
        res = experiment.load_run(r)["result"]
        best = max((s for s in res["summary"] if s["scheme"] == "cross" and s["task"] == "4class"),
                   key=lambda s: s["balanced_accuracy"], default=None)
        rows.append({T("experiment", "deney"): r.name, T("subjects", "katılımcı"): len(res["subjects"]),
                     T("tasks", "görevler"): ", ".join(res["tasks"]), T("schemes", "şemalar"): ", ".join(res["schemes"]),
                     T("minutes", "süre_dk"): round(res["duration_s"] / 60, 1),
                     T("best_4class", "en_iyi_4sınıf"): f"{best['model']} {best['balanced_accuracy']:.3f}" if best else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

st.subheader(T("Module status", "Modül durumu"))
W, I = T("Working", "Çalışıyor"), T("Infrastructure", "Altyapı")
status = pd.DataFrame([
    ("Your EEG", W, T("Your EDF/BDF/FIF/GDF/SET file → Universal Brain embeddings, export",
                      "Kendi EDF/BDF/FIF/GDF/SET dosyanız → Universal Brain embedding'leri, dışa aktarım")),
    ("EEG Explorer", W, T("Real EDF, 64 channels, PSD, band power", "Gerçek EDF, 64 kanal, PSD, bant gücü")),
    ("Brain Atlas", W, T("Electrode map, 2D topography, 3D view, ERD/ERS", "Elektrot haritası, 2B topografi, 3B görünüm, ERD/ERS")),
    ("Universal Brain Lab", W, T("Live embeddings, heatmap, PCA/UMAP, channel separability",
                                 "Canlı embedding, heatmap, PCA/UMAP, kanal ayrışabilirliği")),
    ("Motor Decoder", W, T("CSP+LDA, EEGNet, UB+LR, UB+MLP; pilot results", "CSP+LDA, EEGNet, UB+LR, UB+MLP; pilot sonuçları")),
    ("Robot Simulation", T("Working (replay)", "Çalışıyor (replay)"),
     T("Recorded-EEG replay; live EEG stream needs hardware", "Kayıtlı EEG replay; canlı EEG akışı donanım bekliyor")),
    ("Neuromorphic Lab", W, T("LIF/synapse simulation (synthetic) + SNN distillation (real embeddings)",
                              "LIF/sinaps simülasyonu (sentetik) + SNN damıtma (gerçek embedding)")),
    ("Research Lab", W, T("Model comparison, leakage checks, BrainRobust", "Model karşılaştırma, sızıntı kontrolleri, BrainRobust")),
    ("Paper Lab", W, "SVG/PDF/PNG, CSV, JSON, LaTeX"),
    ("World Model Lab", I, T("Interfaces + toy planning environment (synthetic)", "Arayüzler + oyuncak planlama ortamı (sentetik)")),
], columns=[T("Module", "Modül"), T("Status", "Durum"), T("Scope", "Kapsam")])
st.dataframe(status, hide_index=True)
st.caption(ub.license_note())
