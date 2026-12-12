# Cortex Studio — Araştırma Günlüğü

Tarih: 2026-12-11 · Ortam: Windows 11, `.venv` (Python, torch 2.15.0+cpu), Universal Brain Base (yerel)

Bu günlükteki tüm sayılar bu oturumda gerçekten çalıştırılan kodlardan alınmıştır. Ham çıktılar:
`CortexStudio/results/pilot_20261211_192939/` (results.json, folds.csv, predictions.csv, per_subject.csv, summary.csv)
ve `CortexStudio/results/robust/`. Sentetik simülasyonlar uygulamada ve burada açıkça etiketlenmiştir.

---

## 1. Ortam doğrulaması

| Kontrol | Sonuç |
|---|---|
| GPU (nvidia-smi) | NVIDIA GeForce RTX 5070 Laptop GPU, sürücü 573.22, CUDA 12.8 |
| `.venv` içindeki PyTorch | `2.15.0+cpu` → `torch.cuda.is_available() == False` |
| **CUDA doğrulaması** | **BAŞARISIZ** — donanım var, ama kurulu torch CPU derlemesi. Tüm deneyler CPU'da koştu. |
| Universal Brain API | `load_processor` / `load_encoder` (source/universal_brain) çalışıyor; 4 s pencere → 64 kanal × 8 zaman token × 768 |
| EEGMMIDB | `files/` altında 109 katılımcı, 1526 EDF |
| MNE sample | `%USERPROFILE%\mne_data` mevcut |

Bu günlükteki tüm deneyler CPU'da koştu. Güncelleme (kullanıcı onayıyla): `torch 2.15.0+cu132` kuruldu (aynı
sürüm, CUDA 13.2, sm_120 destekli). CUDA hâlâ kapalı, çünkü sürücü 573.22 CUDA 13.x'i desteklemiyor; sürücü
güncellemesi sonrası `scripts/check_gpu.py` ile doğrulanacak. CPU'da tüm testler yeniden geçti (11/11).

## 2. Veri ve uygunluk

* Görevler: R04/R08/R12 (sol/sağ el hayal), R06/R10/R14 (iki el/iki ayak hayal). T0 dinlenme ayrı tutuldu (etiket −1), sınıflara karıştırılmadı.
* Kanal adları `eegbci.standardize` + `standard_1005` montajı ile standartlaştırıldı.
* Pencere: her işaretin başlangıcından itibaren 4.0 s (640 örnek @160 Hz); pencere hiçbir zaman iki denemeyi kapsamaz (birim testi ile doğrulandı).
* Uygunluk: **105/109** katılımcı uygun. Dışlananlar: S088, S092, S100 (128 Hz / eksik), S104 (eksik deneme). Her uygun katılımcı 90 görev + 90 dinlenme penceresi.
* Pilot: ilk 10 uygun katılımcı (S001–S010), 900 görev denemesi.

## 3. Ön eğitim veri örtüşmesi (önemli uyarı)

EEGMMIDB (`Schalk2004Bci2000`) **Universal Brain ön eğitim korpusunda yer alıyor**
(`neuralbench.plots._models._PT_UNIVERSAL_BRAIN`, ayrıca `source/universal_brain/configs/eeg.yaml` "extended").
Bu nedenle UB tabanlı sonuçlar "görülmemiş veri" üzerinde değildir; encoder bu kayıtları (etiketsiz) görmüş olabilir.
Ölçülen UB başarımı, temiz bir genelleme tahmini için **iyimser sınır** olarak okunmalıdır. Uygulamada her UB
sonucunun yanında bu uyarı gösterilir.

## 4. Değerlendirme tasarımı ve sızıntı kontrolleri

* **Katılımcılar arası (cross):** 5 kat; test = parça i, doğrulama = parça i+1, eğitim = kalanlar. Hiperparametre doğrulamada seçilir, sonra eğitim+doğrulama ile yeniden eğitilir (EEGNet hariç: en iyi doğrulama ağırlıkları tutulur).
* **Katılımcı içi (within):** koşu-çifti rotasyonu ((4,6), (8,10), (12,14)); iç doğrulama koşu bazlı.
* **Rest alignment (RA):** her katılımcının R01 (göz açık taban çizgisi, ayrı koşu, etiketsiz) ortalama UB embedding'i çıkarılır.
* Sızıntı kontrolleri `Recorder` içinde her katta zorunlu (başarısızlıkta istisna): cross katlarında katılımcı kümeleri ayrık ve hiçbir test denemesi eğitim/doğrulamada yok; within'de koşular ayrık;
  dinlenme denemeleri motor sınıflarından dışlanmış; her pencere tek bir denemenin içinde. Ölçekleme/hiperparametre
  yalnız eğitim+doğrulama verisiyle yapılır (sklearn pipeline içinde). **122/122 kontrol geçti.**
* Metrikler: doğruluk, dengeli doğruluk, makro F1, karışıklık matrisi, binom testi p, karar gecikmesi.

## 5. Pilot sonuçları (10 katılımcı, CPU, ~45 dk)

Dengeli doğruluk, ortalama ± SD (cross: 5 kat; within: 30 katılımcı×kat). Şans: 4 sınıf 0.25, 2 sınıf 0.50.

### Katılımcılar arası (görülmemiş katılımcılar)

| Model | 4 sınıf | Sol/Sağ el | Eller/Ayaklar |
|---|---|---|---|
| CSP+LDA | 0.304 ± 0.061 | 0.514 ± 0.034 | 0.542 ± 0.088 |
| **EEGNet** | **0.443 ± 0.061** | **0.765 ± 0.058** | 0.558 ± 0.077 |
| UB+LogReg | 0.302 ± 0.025 | 0.497 ± 0.039 | **0.570 ± 0.106** |
| UB+MLP | 0.272 ± 0.010 | 0.533 ± 0.062 | 0.492 ± 0.048 |
| UB+LogReg (RA) | 0.330 ± 0.070 | 0.520 ± 0.059 | 0.548 ± 0.074 |

### Katılımcı içi

| Model | 4 sınıf | Sol/Sağ el | Eller/Ayaklar |
|---|---|---|---|
| **CSP+LDA** | **0.321 ± 0.227** | **0.640 ± 0.161** | **0.719 ± 0.188** |
| EEGNet | 0.293 ± 0.069 | 0.557 ± 0.120 | 0.506 ± 0.127 |
| UB+LogReg | 0.299 ± 0.114 | 0.545 ± 0.136 | 0.593 ± 0.131 |
| UB+MLP | 0.264 ± 0.092 | 0.555 ± 0.120 | 0.570 ± 0.113 |
| UB+LogReg (RA) | 0.299 (= UB+LogReg) | 0.545 | 0.593 |

Within şemasında RA, tek katılımcı içinde sabit bir öteleme olduğundan LogReg sonucunu değiştirmez — beklenen
sonuç, bir akıl sağlığı kontrolü olarak doğrulandı.

### Yorum

1. Donmuş UB global embedding'i + doğrusal okuyucu, bu pilotta motor hayal için **güçlü değil**: cross 4 sınıfta
   0.302 (şansın biraz üstü), EEGNet'in belirgin altında (Wilcoxon, katılımcı bazında 10/10, p = 0.002).
2. **UB embedding'leri katılımcıya göre kümeleniyor**: silhouette (katılımcı etiketi) 0.30, (sınıf etiketi) −0.01.
   Bu, katılımcılar arası genellemede ana engel. Basit RA ötelemesi 4 sınıfta 0.302 → 0.330'a çıkarıyor.
3. UB Lab'deki kanal-bazlı çözümlenebilirlik C3/C4 civarında tepe yapıyor — fizyolojik olarak beklenen yer; yani
   bilgi kanal-token düzeyinde var, ama ortalama alınmış global vektörde seyreliyor. Sonraki deney: kanal/zaman
   token'ları üzerinde dikkat havuzlama veya ince ayar.
4. **EEGNet'in sol/sağ el başarısı (0.765) göz hareketi/EOG karışıklığından şüphelidir.** NeuralBench aynı veri
   setinde ön (EOG proxy) kanallardan 4 sınıfta %54 raporluyor. Bkz. §6 EOG kontrolü.
5. Katılımcı içi başarıda katılımcılar arası varyans çok büyük (CSP 4 sınıf SD 0.23) — 10 katılımcı az.

### Gecikme (CPU)

| Bileşen | Süre |
|---|---|
| Karar (sınıflandırıcı) | 0.2 – 3.5 ms / deneme |
| UB processor (tüm koşu filtresi + geçici FIF) | ~3445 ms |
| UB encoder | ~355 ms / 4 s pencere |
| Toplu embedding | ~0.45 s / pencere (~80 s / katılımcı) |

UB processor şu an koşu-düzeyi çalışır, akış (streaming) için uygun değildir; canlı kullanım için pencere-düzeyi ön
işleme yazılmalı.

## 6. BrainRobust ve EOG kontrolü

### 6.1 Elektrot sayısı eğrisi (4 sınıf, cross, 10 katılımcı, 5 kat)

`results/robust/brainrobust_4class_20261211_211901.csv`. Alt kümeler 10-20 sisteminde motor korteks öncelikli
seçilir (`cortex/channels.py`); UB embedding'leri her alt küme için ayrıca hesaplanıp önbelleğe alındı.

| Kanal seti | n | CSP+LDA | UB+LogReg |
|---|---|---|---|
| n4 (C3, Cz, C4, FCz) | 4 | 0.273 ± 0.039 | 0.314 ± 0.062 |
| n8 | 8 | 0.318 ± 0.036 | 0.296 ± 0.040 |
| n16 | 16 | 0.290 ± 0.060 | 0.312 ± 0.060 |
| n32 | 32 | 0.279 ± 0.063 | 0.306 ± 0.036 |
| all | 64 | 0.304 ± 0.061 | 0.302 ± 0.025 |
| no_frontal (Fp/AF/F çıkarıldı) | 47 | 0.281 ± 0.062 | 0.288 ± 0.022 |

* "all" satırı pilotla **birebir aynı** (0.304 / 0.302) → hat tekrarlanabilir.
* UB+LogReg 4 elektrotta 64 elektrot kadar iyi; ama 10 katılımcı ve 5 katla tüm farklar SD içinde — anlamlı bir
  sıralama iddia edilemez. Bu deney altyapının çalıştığını gösterir; sonuç çıkarmak için tam 105 katılımcı gerekir.

### 6.2 EOG / göz hareketi kontrolü (sol/sağ el, cross, 10 katılımcı, 5 kat)

`results/robust/brainrobust_lr_eog_20261211_213637.csv`. `no_frontal`, göz hareketine en duyarlı Fp/AF/F
kanallarını (17 kanal) çıkarır, FC/FT'yi tutar.

| Model | 64 kanal | 47 kanal (ön kanalsız) | Fark |
|---|---|---|---|
| CSP+LDA | 0.514 ± 0.034 | 0.541 ± 0.077 | +0.027 |
| **EEGNet** | **0.765 ± 0.058** | **0.674 ± 0.081** | **−0.091** |
| UB+LogReg | 0.497 ± 0.039 | 0.500 ± 0.029 | +0.003 |

Yorum:
* Ön kanallar çıkarılınca EEGNet'in başarısı her katta düştü (kat bazında: 0.823→0.733, 0.809→0.630,
  0.678→0.578, 0.767→0.778, 0.747→0.650). Diğer iki modelde düşüş yok. Bu, EEGNet'in sol/sağ el başarısının
  **bir kısmının ön (göz/EOG) sinyalden geldiğini** destekler.
* Ön kanalsız EEGNet hâlâ 0.674 — şans ve diğer modellerin belirgin üstünde. Ancak göz hareketi artefaktı
  FC/FT ve temporal kanallara da yayılır; bu kontrol karışıklığı **ölçer ama dışlamaz**. Kesin sonuç için
  ICA/regresyonla EOG temizliği veya yalnız C3/Cz/C4 üzerinde EEGNet gerekir (sonraki deney).
* UB+LogReg ve CSP+LDA katılımcılar arası sol/sağ el ayrımında şans düzeyinde kalıyor.
* Uygulamada: Research Lab → BrainRobust sekmesi bu dosyaları okur.

### 6.3 Bulunan ve düzeltilen hata

`cortex/ub.py` encoder'ı yüklerken global `torch.set_grad_enabled(False)` çağırıyordu; aynı süreçte sonradan
EEGNet eğitilince `RuntimeError: element 0 of tensors does not require grad` oluştu (EOG koşusunun ilk denemesi).
Düzeltme: encoder `requires_grad_(False)` ile donduruldu, EEGNet/SNN eğitim döngüleri `torch.enable_grad()`
içine alındı, `tests/test_core.py`'ye regresyon kontrolü eklendi. Pilot sonuçları etkilenmedi (hata sessiz değil,
istisna fırlatır; pilot hatasız tamamlandı). EOG koşusu düzeltilmiş kodla baştan yeniden çalıştırıldı.

## 7. Robot simülasyonu

* Robot, kaydedilmiş denemeler üzerinde gerçek sınıflandırıcı olasılıklarını kullanır (replay). Katılımcı bir
  katta test ise o katın modeli kullanılır (sızıntı yok).
* Eylemler: sol→SOLA DÖN, sağ→SAĞA DÖN, iki el→İLERİ, iki ayak→GERİ, güven < eşik → DUR.
* S001, EEGNet: ham doğruluk %53; eşik 0.40'ta hareketlerin %92'si durdu, yapılan hareketlerin %86'sı doğru.
  UB+LogReg ile %72 durma. Güvenli durma mekanizması çalışıyor; ama bu kadar yüksek durma oranı gerçek kontrol
  için başarımın yetersiz olduğunu gösterir.
* Canlı EEG: `pylsl` + gerçek cihaz yoksa kaynak "kullanılamaz" olarak gösterilir; sahte veri üretilmez.

## 8. Nöromorfik ve dünya modeli

* LIF ağı (E/I, Poisson girdi) — **sentetik simülasyon**, etiketli.
* Gerçek EEG → delta spike kodlaması — gerçek veri.
* NeuroDistill prototipi: UB+MLP öğretmen → 768→128 LIF→4 LIF (snnTorch), kat 0, 60 epoch:
  SNN 0.239 vs öğretmen 0.283 (4 sınıf, test S001–S002). Öğretmenin kendisi şansa yakın olduğundan bu sonuç
  damıtma yöntemini değerlendirmek için yetersiz; altyapı doğrulandı, bilimsel sonuç yok.
* World Model Lab: 2B nokta kütle (sentetik) + doğrusal dinamik + CEM-MPC; hedef isteğe bağlı gerçek EEG tahmininden.

## 9. Eksik / tamamlanmamış özellikler

| Konu | Durum |
|---|---|
| CUDA | torch 2.15.0+cu132 kurulu; NVIDIA sürücüsü (573.22) güncellenmeli, sonra `scripts/check_gpu.py` |
| Tam ölçek (105 katılımcı) | Altyapı hazır (`scripts/embed.py --all`, `run_pilot.py --n 105`), **çalıştırılmadı** (CPU'da ~2.5 saat embedding + uzun EEGNet) |
| Canlı EEG | LSL arayüzü var; cihaz/`pylsl` yok → test edilmedi |
| UB processor gecikmesi | Koşu-düzeyi; akış için yeniden yazılmalı |
| NeuroReward / NeuroJEPA / DINO-WM | Arayüz + plan; ErrP veri seti ve görsel modeller indirilmedi |
| NeuroDistill | Yalnız okuyucu damıtılıyor; encoder hâlâ UB |
| NeuroBudget / MicroCortex | Ölçüm (SynOp, parametre, gecikme) altyapısı var; donanım hedefi yok |
| Brian2 | Kullanılmadı (snnTorch + NumPy LIF yeterli) |
| Within şeması modelleri | Diske kaydedilmiyor (yalnızca cross katları + deploy modelleri) |
| Lisans | Model ağırlıkları CC BY-NC 4.0 → ticari kullanım yok; uygulamada gösteriliyor |

## 10. Faz 1: paylaşılabilir hâle getirme (2026-12-12)

- Repo kökü `CortexStudio/` klasörüne taşındı (git geçmişi korundu). Klonlayan kişi doğrudan `app.py`, `cortex/` ve `README.md` görür.
- Yollar ayarlanabilir hâle geldi. Sıra: ortam değişkeni, `cortex.toml`, otomatik algılama, son olarak HF Hub (`base`).
  - Eski yerleşim (stüdyo Universal Brain klasörünün içinde) değişmeden çalışır.
- `python -m cortex setup | doctor | studio | embed` eklendi.
  - `setup` modeli `weights/` altına indirir (CC BY-NC onayı ister) ve EEGMMIDB'yi MNE ile `data/` altına çeker.
  - Test edildi: S002, 8 koşu, 17 MB, 32 s.
  - Uygunluk önbelleği artık veri klasörüne göre ayrı tutuluyor.
- **Your EEG** modülü (`cortex/userdata.py`):
  - Desteklenen biçimler: EDF/BDF/FIF/GDF/SET.
  - 10-05 kanal eşleme: önek/sonek temizliği, bipolar adın ilk elektrotu.
  - Embedding, PCA, benzerlik haritası, npz/csv indirme.
  - Annotation kontrolü: zamanda ardışık 5 blokla çapraz doğrulama + 100 permütasyon.
    - S001 R04'te (30 pencere, 3 sınıf) dengeli doğruluk 0,277; permütasyon ortalaması 0,292; p = 0,61, yani şans düzeyinde.
    - Tek kayıt ve sınıf başına 7-16 pencereyle bu beklenen bir sonuçtur. Genelleme iddiası değildir.
- Paket ve dokümanlar:
  - `pyproject.toml` (Apache-2.0 lisansı, `cortex` komutu), `requirements.txt`, `NOTICE`, `CONTRIBUTING.md`.
  - İngilizce `README.md` ve `notebooks/quickstart.ipynb`.
  - Pilot grafiği `scripts/make_readme_figures.py` ile kayıtlı sonuçlardan üretiliyor; yeniden hesaplama yapılmıyor.
- Eksik bağımlılıklar paket tanımına eklendi: `braindecode` (EEGNet), `umap-learn`, `matplotlib`; `pylsl` isteğe bağlı (`[live]`).
- Gözlem: pilde (Windows "Dengeli" güç planı) CPU matmul hızı yaklaşık 34 GFLOP/s'ye düştü ve UB encoder 4 pencere için 11-25 s sürdü.
  - Şarjdayken ölçülen değer yaklaşık 355 ms/pencereydi.
  - Gecikme ölçümleri şarjda yapılmalı.
- Açık kalanlar:
  - Arayüz Türkçe; İngilizce arayüz gerekiyor.
  - Colab defteri repo herkese açık olmadan Colab'da denenemez.
  - Tam 105 katılımcılı koşu yapılmadı.
