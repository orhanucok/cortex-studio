# Cortex Studio — NeuroAI araştırma platformu

Cortex Studio, bu klasördeki **yerel Universal Brain Base** modelini (130M parametre, `model.safetensors` +
`config.json`, `source/universal_brain` API'si) ve **PhysioNet EEGMMIDB** veri setini kullanan modüler bir
araştırma uygulamasıdır. Görselleştirmenin ötesinde gerçek deneyler çalıştırır, sonuçları kaydeder ve
makaleye hazır çıktılar üretir.

> **Lisans:** Universal Brain ağırlıkları **CC BY-NC 4.0** — ticari kullanım yoktur. Kaynak kodu MIT.
> EEGMMIDB: ODC-By 1.0 (atıf gerekir: Schalk ve ark. 2004; Goldberger ve ark. 2000).
> Bu yazılım klinik tanı veya bireysel karar için değildir.

## Başlatma

Masaüstündeki `UniversalBrain` klasöründe **`RUN_STUDIO.bat`** dosyasına çift tıklayın. Tarayıcı
`http://localhost:8501` adresinde açılır. Elle başlatmak için:

```powershell
cd "$env:OneDrive\Desktop\UniversalBrain\CortexStudio"
..\.venv\Scripts\python.exe -m streamlit run app.py
```

## Modüller

| Modül | Ne yapar | Veri |
|---|---|---|
| Dashboard | Model, GPU (sürücü + PyTorch CUDA ayrı ayrı), RAM, veri seti, önbellek ve deney durumu | gerçek |
| EEG Explorer | Katılımcı/koşu seçimi, 64 kanal sinyal, zaman aralığı, filtre, PSD, koşula göre PSD, bant gücü | gerçek |
| Brain Atlas | 10-05 elektrot haritası, sınıf başına ERD/ERS topografileri, 3B elektrot görünümü | gerçek (kafa yüzeyi şematik) |
| Universal Brain Lab | Canlı embedding (EEGMMIDB veya MNE Sample), token heatmap, PCA/UMAP, siluet, kanal başına çözülebilirlik, RSA | gerçek |
| Motor Decoder | CSP+LDA, EEGNet, UB+LogReg, UB+MLP karşılaştırması; karışıklık matrisleri; tek deneme tahmini | gerçek |
| Robot Simulation | Gerçek sınıflandırıcı olasılıklarıyla hareket eden sanal robot; güven eşiği altında DUR; replay ve canlı mod ayrı | gerçek tahmin + sentetik fizik |
| Neuromorphic Lab | LIF/sinaps ağı, raster ve membran potansiyeli; gerçek EEG'nin delta-spike kodlaması; UB→SNN damıtma | sentetik nöronlar + gerçek embedding |
| Research Lab | Model tabloları, Wilcoxon testleri, sızıntı kontrolleri, BrainRobust eğrileri, araştırma hatları | gerçek |
| Paper Lab | SVG/PDF/PNG şekiller, LaTeX tablo, CSV/JSON dışa aktarım | gerçek |
| World Model Lab | WorldModel/Planner arayüzleri; öğrenilmiş dinamik + CEM-MPC referans hattı; EEG tahmininden hedef | sentetik ortam |

Sentetik her şey arayüzde turuncu **SENTETİK SİMÜLASYON** rozetiyle işaretlidir.

## Komut satırı

```powershell
cd "$env:OneDrive\Desktop\UniversalBrain\CortexStudio"
..\.venv\Scripts\python.exe scripts\embed.py --n 10          # pilot embedding önbelleği
..\.venv\Scripts\python.exe scripts\embed.py --all           # 105 uygun katılımcının tümü
..\.venv\Scripts\python.exe scripts\run_pilot.py             # pilot deney (10 katılımcı)
..\.venv\Scripts\python.exe scripts\run_pilot.py --all --schemes cross   # ölçeklendirme
..\.venv\Scripts\python.exe scripts\run_robust.py --n 10     # BrainRobust: 4/8/16/32/64 elektrot + ön kanalsız kontrol
..\.venv\Scripts\python.exe tests\test_core.py               # testler
```

## Klasör yapısı

```
CortexStudio/
  app.py                 Streamlit girişi (çok sayfalı gezinme)
  cortex/                çekirdek kütüphane
    data.py              EEGMMIDB okuma, kanal standardizasyonu, etiketler, uygunluk, pencereler
    channels.py          elektrot alt kümeleri (BrainRobust, EOG kontrolü)
    ub.py                Universal Brain (yerel) sarmalayıcı + embedding önbelleği
    decoders.py          CSP+LDA, EEGNet, UB+LogReg, UB+MLP
    experiment.py        sızıntı kontrollü deney çerçevesi (katılımcı-bağımsız / katılımcıya özgü)
    robot.py             robot kinematiği, karar kuralı, replay ve canlı (LSL) kaynakları
    snn.py               LIF simülatörü, delta kodlama, NeuroDistill (snnTorch)
    worldmodel.py        dünya modeli arayüzleri, nokta-kütle ortamı, CEM planlayıcı, araştırma hatları
    paper.py             matplotlib yayın şekilleri, LaTeX tabloları
    spectral.py, system.py, ui.py, paths.py
  views/                 her modülün sayfası
  scripts/               embed.py, run_pilot.py, run_robust.py
  tests/test_core.py
  cache/embeddings/      Universal Brain embedding önbelleği (S###_<kanal kümesi>.npz)
  cache/epochs/          filtrelenmiş 4 s pencereler
  results/<deney>/       results.json, summary.csv, folds.csv, predictions.csv, per_subject.csv
  models/<deney>/        eğitilmiş sınıflandırıcılar (.joblib), kat haritaları
```

## Deney tasarımı (özet)

- **Koşular:** R04/R08/R12 sol–sağ el hayali; R06/R10/R14 iki el–iki ayak hayali. T0 dinlenme ayrı tutulur.
- **Pencere:** ipucu başlangıcından itibaren 4,0 s (denemeler 4,1–4,2 s) — iki deneme aynı pencereye girmez.
- **Kanallar:** `mne.datasets.eegbci.standardize` + `standard_1005` montajı (64 kanal, ör. `Fc5.` → `FC5`).
- **Uygunluk:** 160 Hz, 64 kanal, 6 hayal koşusu tam; S088, S092, S100, S104 dışlandı → 105 uygun katılımcı.
- **Değerlendirme:** (1) katılımcı-bağımsız 5 kat (eğitim / doğrulama / test kişileri ayrık), (2) katılımcıya özgü,
  koşu çiftleri bazında 3 kat (bir koşu asla bölünmez). Hiperparametreler yalnız doğrulama verisinde seçilir.
- **Metrikler:** doğruluk, dengeli doğruluk, makro F1, karışıklık matrisi, binom testi, sınıflandırıcı gecikmesi ve
  Universal Brain tek pencere özellik gecikmesi.

Ayrıntılar ve sonuçlar: `RESEARCH_LOG.md`.

## GPU etkinleştirme (RTX 5070)

**Durum (2026-12-11):** `.venv`'e PyTorch **`2.15.0+cu132`** (CUDA 13.2 derlemesi, `sm_120` = RTX 50 / Blackwell
destekli) kuruldu. Sürüm aynı kaldı; yalnızca `torch` paketi değişti (`--no-deps`). Önceki ortamın yedeği:
`CortexStudio\cache\pip_freeze_before_cuda.txt`.

Neden cu132: `2.15.0`'ın tek CUDA derlemesi CUDA 13.2 içindir. `cu128` dizinindeki en yeni sürüm 2.11.0'dır ve
ona inmek torchvision 0.29'u (torch ≥ 2.14 ister) bozardı.

**Kalan adım — NVIDIA sürücüsü:** mevcut sürücü 573.22 yalnızca CUDA 12.8'i destekliyor; CUDA 13.x en az R580,
CUDA 13.2 için NVIDIA'nın Linux karşılığı R595 dalı. Güncel sürücüyü NVIDIA App'ten veya
https://www.nvidia.com/Download/index.aspx adresinden (RTX 5070 Laptop GPU) kurun, ardından doğrulayın:

```powershell
cd "$env:OneDrive\Desktop\UniversalBrain\CortexStudio"
..\.venv\Scripts\python.exe scripts\check_gpu.py
```

Betik GPU'yu, matmul doğruluğunu ve aynı gerçek EEG pencerelerinde Universal Brain'in CPU/GPU çıktısını ve
hızını karşılaştırır. Sürücü güncellenene kadar her şey CPU'da çalışmaya devam eder (testler 11/11 geçti).
Kod cihazı otomatik seçer (`CORTEX_DEVICE=cpu` ile zorlanabilir). Not: `torchvision`/`torchaudio` CPU derlemeleri
olarak kaldı — Cortex Studio bunların GPU işlemlerini kullanmıyor.

Geri almak için:

```powershell
cd "$env:OneDrive\Desktop\UniversalBrain"
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```
