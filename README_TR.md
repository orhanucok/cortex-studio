# Cortex Studio: beyin temel modelleri için açık araştırma laboratuvarı

Cortex Studio, Meta'nın [Universal Brain](https://github.com/facebookresearch/universal-brain) modelini
gerçek EEG üzerinde çalıştıran yerel bir araştırma uygulamasıdır. Modeli klasik çözücülerle sızıntı
kontrollü bölmelerde karşılaştırır ve kendi kayıtlarınızı modelden geçirmenizi sağlar.
[English README](README.md) · [Araştırma günlüğü](RESEARCH_LOG.md)

> **Resmî değildir.** Cortex Studio bağımsız bir projedir; Meta ile bağlantısı yoktur.
> Modeli dağıtmaz: Universal Brain ağırlıklarını kullanıcı kendisi indirir. Ağırlıklar **CC BY-NC 4.0**
> lisanslıdır, ticari kullanım yasaktır. Bizim kodumuz Apache-2.0'dır. EEGMMIDB ODC-By 1.0 lisanslıdır
> (atıf: Schalk ve ark. 2004; Goldberger ve ark. 2000). Klinik kullanım için değildir.

## Kurulum

Python 3.12+, [git](https://git-scm.com/downloads) (pip, `universal-brain` paketini GitHub'dan çeker) ve yaklaşık 1 GB disk alanı gerekir.

```powershell
git clone https://github.com/orhanucok/cortex-studio
cd cortex-studio
python -m venv .venv
.venv\Scripts\activate
pip install -e .
python -m cortex setup     # model (CC BY-NC 4.0 onayı ister) + 10 EEGMMIDB katılımcısı
python -m cortex doctor    # ortam kontrolü + tek gerçek pencere testi
python -m cortex studio    # http://localhost:8501
```

Ya da `run_studio.bat` dosyasına çift tıklayın (macOS/Linux için `./run_studio.sh`).

Ayarlar `cortex.toml` dosyasında tutulur ve ortam değişkenleri bu dosyayı geçersiz kılar:

- `CORTEX_MODEL`: yerel bir klasör ya da `xtiny|tiny|small|base`
- `CORTEX_EEGMMIDB`: veri seti klasörü
- `CORTEX_DEVICE`: `cpu` veya `cuda`

Universal Brain klasörünün içine kurulmuş eski yerleşim (`config.json` + `model.safetensors` + `files/`) otomatik tanınır.

Diğer komutlar:

```powershell
python -m cortex setup --all            # 109 katılımcının tümü (~1,9 GB)
python -m cortex setup --model tiny     # küçük model (200 MB), CPU'da daha hızlı
python -m cortex embed kayit.edf        # kendi kaydınız -> kayit.ub.npz
```

## Modüller

| Modül | Ne yapar | Veri |
|---|---|---|
| Your EEG | EDF/BDF/FIF/GDF/SET yükleme, 10-05 kanal eşleme, embedding, PCA, benzerlik haritası, permütasyonlu annotation kontrolü, npz/csv indirme | sizin dosyanız |
| Dashboard | Model, GPU (sürücü ve PyTorch CUDA ayrı ayrı), RAM, veri seti, önbellek ve deney durumu | gerçek |
| EEG Explorer | 64 kanal sinyal, filtre, PSD, bant gücü, olaylar | gerçek |
| Brain Atlas | 10-05 elektrot haritası, ERD/ERS topografileri, 3B görünüm | gerçek |
| Universal Brain Lab | Canlı embedding, token heatmap, PCA/UMAP, kanal başına ayrışabilirlik, RSA | gerçek |
| Motor Decoder | CSP+LDA, EEGNet, UB+LogReg, UB+MLP; katılımcı-bağımsız ve katılımcıya özgü | gerçek |
| Robot Simulation | Gerçek sınıflandırıcı olasılıklarıyla hareket eden robot; güven düşükse DUR | gerçek tahmin, sentetik fizik |
| Research Lab | İstatistik, sızıntı denetimi, BrainRobust (4–64 elektrot), EOG kontrolü | gerçek |
| Neuromorphic Lab | LIF ağları, gerçek EEG'nin spike kodlaması, UB→SNN damıtma | sentetik nöron, gerçek embedding |
| Paper Lab | SVG/PDF/PNG şekiller, LaTeX tablo, CSV/JSON | gerçek |
| World Model Lab | Planlayıcı arayüzleri ve oyuncak ortam | sentetik |

Sentetik her şey arayüzde turuncu **SENTETİK SİMÜLASYON** rozetiyle işaretlidir.

Arayüz varsayılan olarak İngilizcedir. Türkçe için kenar çubuğundaki **EN / TR** düğmesini kullanın, adrese `?lang=tr` ekleyin (ör. `http://localhost:8501/?lang=tr`) ya da `CORTEX_LANG=tr` ortam değişkenini ayarlayın.

## Deneyi yeniden üretmek

```powershell
python scripts\embed.py --n 10              # embedding önbelleği
python scripts\run_pilot.py                 # pilot: 4 çözücü x 3 görev x 2 şema
python scripts\run_pilot.py --all --schemes cross   # 105 uygun katılımcının tümü
python scripts\run_robust.py --n 10         # BrainRobust + EOG kontrolü
python scripts\make_readme_figures.py       # README grafiği
python tests\test_core.py                   # testler
```

Tasarımın özeti şöyle:

- **Koşular:** R04/R08/R12 sol/sağ el, R06/R10/R14 iki el/iki ayak hayali.
- **Pencereler:** ipucundan itibaren 4,0 s. T0 dinlenme hiçbir zaman motor etiketi almaz.
- **Bölmeler:**
  - Katılımcı-bağımsız: 5 kat; eğitim, doğrulama ve test kişileri birbirinden ayrık.
  - Katılımcıya özgü: koşu çiftleriyle; bir koşu asla bölünmez.
- **Hiperparametreler:** yalnızca doğrulama verisiyle seçilir.
- **Uygunluk:** sorunlu kayıtlar (S088, S092, S100, S104) dışlanır, 105 uygun katılımcı kalır.

Sonuçlar ve sınırlılıklar için bkz. `RESEARCH_LOG.md`. EEGMMIDB, Universal Brain'in ön eğitim verisinde yer
aldığı için UB sonuçları iyimser bir üst sınır olarak okunmalıdır.

## Klasör yapısı

```
app.py                 Streamlit girişi
cortex/                çekirdek kütüphane (paths, data, ub, userdata, decoders, experiment, robot, snn, ...)
cortex/cli.py          python -m cortex setup | doctor | studio | embed
views/                 sayfalar
scripts/               embed, run_pilot, run_robust, check_gpu, make_readme_figures
notebooks/             quickstart.ipynb
results/               pilot sonuç tabloları (repoda)
cache/ models/ weights/ data/   yerel; git'e girmez
```

## GPU

PyTorch'un sürücünüze uygun CUDA derlemesini [pytorch.org](https://pytorch.org/get-started/locally/)
adresinden `pip install -e .` komutundan **önce** kurun. RTX 50 serisi (Blackwell, sm_120) CUDA 12.8 veya üstünü ve bunu destekleyen bir sürücüyü ister.
Doğrulamak için `python scripts/check_gpu.py` çalıştırın: betik GPU'yu ve aynı gerçek EEG pencerelerinde CPU/GPU çıktısını karşılaştırır. Kod cihazı otomatik seçer;
CPU'yu zorlamak için `CORTEX_DEVICE=cpu` kullanın.
