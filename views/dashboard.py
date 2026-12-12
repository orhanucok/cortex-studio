import pandas as pd
import streamlit as st

from cortex import data, experiment, paths, system, ub, ui

ui.hero("Dashboard", "Model, donanım, veri seti ve deneylerin anlık durumu.", [ui.REAL])


@st.cache_data(ttl=30, show_spinner=False)
def _gpu():
    return system.gpu_status()


@st.cache_data(show_spinner="Katılımcı uygunluğu kontrol ediliyor…")
def _elig():
    return data.eligibility_table()


gpu, ram, model = _gpu(), system.ram_status(), system.model_status()
ready = ui.dataset_ready()
elig = _elig() if ready else pd.DataFrame(columns=["subject", "eligible", "reason", "sfreq", "n_task_trials"])

c = st.columns(4)
with c[0]:
    if model["local"]:
        ui.card("Universal Brain", f"{model['n_parameters'] / 1e6:.0f}M parametre" if model["n_parameters"] else "—",
                f"yerel · model.safetensors {model['weights_mb']:.0f} MB · adım {model['global_step']}")
    else:
        ui.card("Universal Brain", f"universal-brain-{model['model']}",
                "Hugging Face Hub · ilk kullanımda indirilir")
with c[1]:
    if gpu.get("driver_ok"):
        ui.card("GPU (sürücü)", gpu["name"].replace("NVIDIA GeForce ", ""),
                f"{gpu['mem_used_mb']:.0f}/{gpu['mem_total_mb']:.0f} MB · {gpu['util']:.0f}% · {gpu['temp_c']:.0f}°C")
    else:
        ui.card("GPU", "Bulunamadı", "nvidia-smi yok")
with c[2]:
    ok = gpu.get("torch_cuda_available")
    ui.card("PyTorch CUDA", "Aktif" if ok else "Kapalı",
            f"torch {gpu.get('torch')} · CUDA build: {gpu.get('torch_cuda_build') or 'yok (CPU)'}")
with c[3]:
    ui.card("RAM", f"{ram['used_gb']:.1f}/{ram['total_gb']:.1f} GB", f"{ram['cpu_count']} mantıksal çekirdek · CPU %{ram['cpu_percent']:.0f}")

if gpu.get("driver_ok") and not gpu.get("torch_cuda_available") and gpu.get("torch_cuda_build"):
    st.warning(
        f"**CUDA doğrulaması: başarısız — sürücü eski.** PyTorch CUDA {gpu['torch_cuda_build']} derlemesi "
        f"({gpu.get('torch')}) kurulu, fakat NVIDIA sürücüsü {gpu.get('driver')} yalnızca CUDA {gpu.get('driver_cuda')}'i "
        "destekliyor. NVIDIA'nın güncel sürücüsünü (R595 veya üstü) kurun, sonra `scripts/check_gpu.py` ile doğrulayın. "
        "O zamana kadar her şey CPU'da çalışır.")
elif gpu.get("driver_ok") and not gpu.get("torch_cuda_available"):
    st.warning(
        f"**CUDA doğrulaması: başarısız.** Sürücü {gpu['name']} kartını görüyor (CUDA {gpu.get('driver_cuda')}), "
        f"fakat sanal ortamdaki PyTorch **CPU derlemesi** ({gpu.get('torch')}). Tüm çıkarım ve eğitim şu an CPU'da "
        "çalışıyor. RTX 50 serisi (Blackwell, sm_120) için CUDA 12.8+ ile derlenmiş PyTorch gerekir — "
        "README_TR.md'deki 'GPU etkinleştirme' bölümüne bakın.")
elif gpu.get("torch_cuda_available"):
    st.success(f"CUDA doğrulandı: {gpu.get('torch_device')} · compute {gpu.get('capability')} · "
               f"matmul testi {'geçti' if gpu.get('cuda_matmul_ok') else 'BAŞARISIZ'}")

st.subheader("Veri setleri")
if not ready:
    ui.setup_hint()
c = st.columns(4)
with c[0]:
    ui.card("PhysioNet EEGMMIDB", f"{len(elig)} katılımcı", f"{len(list(paths.EEGMMIDB_DIR.rglob('*.edf')))} EDF dosyası")
with c[1]:
    ui.card("Uygun katılımcı", f"{int(elig.eligible.astype(bool).sum())}", "160 Hz · 64 kanal · 6 hayal koşusu tam")
with c[2]:
    ui.card("MNE Sample", "Var" if paths.MNE_SAMPLE.is_dir() else "Yok", str(paths.MNE_SAMPLE.name))
with c[3]:
    cached = ub.cached_subjects()
    ui.card("Embedding önbelleği", f"{len(cached)} katılımcı", f"{system.dir_size_mb(paths.EMBED_CACHE):.0f} MB · cache/embeddings")

with st.expander("Dışlanan katılımcılar ve nedenleri"):
    st.dataframe(elig[~elig.eligible.astype(bool)][["subject", "reason", "sfreq", "n_task_trials"]], hide_index=True)

st.subheader("Deneyler")
runs = experiment.list_runs()
if not runs:
    st.info("Henüz kayıtlı deney yok. `python scripts/run_pilot.py` ile pilot deneyi çalıştırın.")
else:
    rows = []
    for r in runs:
        res = experiment.load_run(r)["result"]
        best = max((s for s in res["summary"] if s["scheme"] == "cross" and s["task"] == "4class"),
                   key=lambda s: s["balanced_accuracy"], default=None)
        rows.append(dict(deney=r.name, katılımcı=len(res["subjects"]), görevler=", ".join(res["tasks"]),
                         şemalar=", ".join(res["schemes"]), süre_dk=round(res["duration_s"] / 60, 1),
                         en_iyi_4sınıf=f"{best['model']} {best['balanced_accuracy']:.3f}" if best else "—"))
    st.dataframe(pd.DataFrame(rows), hide_index=True)

st.subheader("Modül durumu")
status = pd.DataFrame([
    ("EEG Explorer", "Çalışıyor", "Gerçek EDF, 64 kanal, PSD, bant gücü"),
    ("Brain Atlas", "Çalışıyor", "Elektrot haritası, 2B topografi, 3B görünüm, ERD/ERS"),
    ("Universal Brain Lab", "Çalışıyor", "Canlı embedding, heatmap, PCA/UMAP, kanal ayrışabilirliği"),
    ("Motor Decoder", "Çalışıyor", "CSP+LDA, EEGNet, UB+LR, UB+MLP; pilot sonuçları"),
    ("Robot Simulation", "Çalışıyor (replay)", "Kayıtlı EEG replay; canlı EEG akışı donanım bekliyor"),
    ("Neuromorphic Lab", "Çalışıyor", "LIF/sinaps simülasyonu (sentetik) + SNN damıtma (gerçek embedding)"),
    ("Research Lab", "Çalışıyor", "Model karşılaştırma, sızıntı kontrolleri, BrainRobust"),
    ("Paper Lab", "Çalışıyor", "SVG/PDF/PNG, CSV, JSON, LaTeX"),
    ("World Model Lab", "Altyapı", "Arayüzler + oyuncak planlama ortamı (sentetik)"),
], columns=["Modül", "Durum", "Kapsam"])
st.dataframe(status, hide_index=True)
st.caption(ub.LICENSE_NOTE)
