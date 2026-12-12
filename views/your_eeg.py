"""Your EEG: upload a recording, embed it with Universal Brain, explore and download."""

import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cortex import paths, ub, ui, userdata

ui.hero("Your EEG", "Kendi kaydınızı yükleyin: Universal Brain embedding'leri, görselleştirme ve indirme.",
        [ui.REAL])

st.markdown(
    "EDF, BDF, FIF, GDF veya EEGLAB .set dosyası yükleyin (BrainVision gibi çok dosyalı biçimler için: "
    "`python -m cortex embed kayit.vhdr`). Kanal adları 10-05 sistemine eşlenir "
    "(`Fp1`, `C3`, `EEG Cz-REF`…); konumu bilinmeyen kanallar çıkarılır. Dosya yalnızca bu "
    "bilgisayarda işlenir.")

up = st.file_uploader("Kayıt dosyası", type=list(userdata.UPLOAD_EXTENSIONS))
if up is None:
    st.info("Dosya yüklenince kanal eşlemesi, pencere ayarları ve embedding burada görünür.")
    st.caption(ub.LICENSE_NOTE)
    st.stop()


@st.cache_resource(show_spinner="Dosya okunuyor…", max_entries=2)
def _read(name: str, payload: bytes):
    return userdata.prepare(userdata.read_upload(name, payload))


try:
    prep = _read(up.name, up.getvalue())
except Exception as exc:  # unreadable file or no 10-05 channel
    st.error(f"Okunamadı: {exc}")
    st.stop()

raw = prep.raw
c = st.columns(4)
with c[0]: ui.card("Kanal", f"{len(raw.ch_names)}", f"{len(prep.dropped)} çıkarıldı")
with c[1]: ui.card("Süre", f"{raw.times[-1]:.1f} s", f"{raw.info['sfreq']:.0f} Hz")
with c[2]: ui.card("Annotation", f"{len(raw.annotations)}", ", ".join(sorted(set(raw.annotations.description))[:6]) or "yok")
with c[3]: ui.card("Model", "yerel" if paths.MODEL_IS_LOCAL else f"HF · {paths.MODEL}", ub.get_model().device if ub._model else "henüz yüklenmedi")
for note in prep.notes:
    st.caption(note)
with st.expander("Kanal eşlemesi"):
    st.dataframe(pd.DataFrame([dict(dosya=k, standart=v) for k, v in prep.matched.items()]
                              + [dict(dosya=k, standart="— çıkarıldı") for k in prep.dropped]), hide_index=True)

st.subheader("Pencereler")
c = st.columns(3)
window = c[0].select_slider("Pencere (s)", [2.0, 4.0, 8.0], value=4.0,
                            help="Model 8 s pencerelerle ön eğitildi; EEGMMIDB deneyleri 4 s kullanıyor.")
step = c[1].select_slider("Adım (s)", [1.0, 2.0, 4.0, 8.0], value=window if window <= 8 else 4.0,
                          help="Adım < pencere ise pencereler örtüşür; o zaman çözümleme kontrolü kapalıdır.")
n_all = len(userdata.window_starts(raw, window, step))
max_w = c[2].number_input("En fazla pencere", 1, max(n_all, 1), min(n_all, 150),
                          help="CPU'da pencere başına ~0.1-0.5 s sürer.")

if st.button(f"Embed et ({min(max_w, n_all)} pencere)", type="primary", disabled=n_all == 0):
    with st.spinner("Universal Brain çalışıyor…"):
        st.session_state["your_eeg"] = dict(key=(up.name, up.size, window, step, max_w),
                                             res=userdata.embed(prep, window, step, int(max_w)))
if n_all == 0:
    st.warning(f"Kayıt bir {window:g} s pencereden kısa.")

state = st.session_state.get("your_eeg")
if not state or state["key"] != (up.name, up.size, window, step, max_w):
    st.caption(ub.LICENSE_NOTE)
    st.stop()
res = state["res"]
glob, labels, starts = res["glob"], res["labels"], res["starts"]
shown = np.where(labels == "", "(annotation yok)", labels)

st.subheader("Embedding uzayı")
from sklearn.decomposition import PCA  # noqa: E402

xy = PCA(2).fit_transform(glob)
df = pd.DataFrame(dict(PC1=xy[:, 0], PC2=xy[:, 1], etiket=shown, başlangıç_s=starts))
c = st.columns(2)
with c[0]:
    fig = px.scatter(df, x="PC1", y="PC2", color="etiket", hover_data=["başlangıç_s"],
                     title="PCA (pencere başına ortalama token)")
    ui.plot(ui.fig_layout(fig, 420), width="stretch")
with c[1]:
    g = glob / np.linalg.norm(glob, axis=1, keepdims=True)
    fig = go.Figure(go.Heatmap(z=g @ g.T, x=starts, y=starts, colorscale="Viridis", colorbar=dict(title="cos")))
    fig.update_layout(title="Pencereler arası kosinüs benzerliği", xaxis_title="s", yaxis_title="s")
    ui.plot(ui.fig_layout(fig, 420), width="stretch")

norms = np.linalg.norm(res["chan"].astype(np.float32), axis=2).mean(0)
fig = px.bar(x=res["channels"], y=norms, labels=dict(x="kanal", y="‖embedding‖"),
             title="Kanal başına ortalama embedding normu")
ui.plot(ui.fig_layout(fig, 300), width="stretch")

st.subheader("Annotation çözümleme kontrolü")
if step < window:
    st.info("Örtüşen pencerelerde bloklu çapraz doğrulama da sızdırır; bu kontrol için adımı pencereye eşitleyin.")
else:
    st.caption("Aynı kayıttan pencereler zamanca birbirine bağımlıdır. Bu kontrol, embedding'in annotation "
               "bilgisini taşıyıp taşımadığına bakar (zamanda ardışık 5 blokla çapraz doğrulama + etiket "
               "permütasyonu). Başka bir oturuma veya kişiye genelleme iddiası değildir.")
    if st.button("Kontrolü çalıştır"):
        with st.spinner("Lojistik regresyon + 100 permütasyon…"):
            out = userdata.blocked_decoding(glob, labels)
        if out is None:
            st.warning("En az 5 pencereli iki annotation sınıfı gerekiyor.")
        else:
            c = st.columns(3)
            with c[0]: ui.card("Dengeli doğruluk", f"{out['balanced_accuracy']:.3f}", f"şans {out['chance']:.3f}")
            with c[1]: ui.card("Permütasyon ortalaması", f"{out['null_mean']:.3f}", f"{out['n_permutations']} permütasyon")
            with c[2]: ui.card("p değeri", f"{out['p_value']:.3f}", " · ".join(f"{k}: {v}" for k, v in out["counts"].items()))

st.subheader("İndir")
buf = io.BytesIO()
userdata.save_npz(buf, res, up.name)
c = st.columns(2)
c[0].download_button("Embedding'ler (.npz)", buf.getvalue(), file_name=f"{up.name}.ub.npz")
table = pd.DataFrame(glob, columns=[f"d{i}" for i in range(glob.shape[1])])
table.insert(0, "label", labels)
table.insert(0, "start_s", starts)
c[1].download_button("Global embedding (.csv)", table.to_csv(index=False).encode(), file_name=f"{up.name}.ub.csv")
st.caption(f"npz: glob (n, {glob.shape[1]}), chan (n, kanal, {glob.shape[1]}), time (n, yama, {glob.shape[1]}), "
           f"starts, labels, channels · {ub.LICENSE_NOTE}")
