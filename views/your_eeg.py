"""Your EEG: upload a recording, embed it with Universal Brain, explore and download."""

import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cortex import paths, ub, ui, userdata
from cortex.i18n import T

ui.hero("Your EEG", T("Upload your own recording: Universal Brain embeddings, visualisation and download.",
                      "Kendi kaydınızı yükleyin: Universal Brain embedding'leri, görselleştirme ve indirme."),
        [ui.REAL])

st.markdown(T(
    "Upload an EDF, BDF, FIF, GDF or EEGLAB .set file (for multi-file formats such as BrainVision: "
    "`python -m cortex embed recording.vhdr`). Channel names are mapped to the 10-05 system "
    "(`Fp1`, `C3`, `EEG Cz-REF`…); channels with no known position are dropped. The file is processed "
    "on this computer only.",
    "EDF, BDF, FIF, GDF veya EEGLAB .set dosyası yükleyin (BrainVision gibi çok dosyalı biçimler için: "
    "`python -m cortex embed kayit.vhdr`). Kanal adları 10-05 sistemine eşlenir "
    "(`Fp1`, `C3`, `EEG Cz-REF`…); konumu bilinmeyen kanallar çıkarılır. Dosya yalnızca bu "
    "bilgisayarda işlenir."))

up = st.file_uploader(T("Recording file", "Kayıt dosyası"), type=list(userdata.UPLOAD_EXTENSIONS))
if up is None:
    st.info(T("Once a file is uploaded, the channel mapping, window settings and embeddings appear here.",
              "Dosya yüklenince kanal eşlemesi, pencere ayarları ve embedding burada görünür."))
    st.caption(ub.license_note())
    st.stop()


@st.cache_resource(show_spinner=T("Reading file…", "Dosya okunuyor…"), max_entries=2)
def _read(name: str, payload: bytes):
    return userdata.prepare(userdata.read_upload(name, payload))


try:
    prep = _read(up.name, up.getvalue())
except Exception as exc:  # unreadable file or no 10-05 channel
    st.error(T(f"Could not read the file: {exc}", f"Okunamadı: {exc}"))
    st.stop()

raw = prep.raw
c = st.columns(4)
with c[0]: ui.card(T("Channels", "Kanal"), f"{len(raw.ch_names)}", T(f"{len(prep.dropped)} dropped", f"{len(prep.dropped)} çıkarıldı"))
with c[1]: ui.card(T("Duration", "Süre"), f"{raw.times[-1]:.1f} s", f"{raw.info['sfreq']:.0f} Hz")
with c[2]: ui.card(T("Annotations", "Annotation"), f"{len(raw.annotations)}",
                   ", ".join(sorted(set(raw.annotations.description))[:6]) or T("none", "yok"))
with c[3]: ui.card("Model", T("local", "yerel") if paths.MODEL_IS_LOCAL else f"HF · {paths.MODEL}",
                   ub.get_model().device if ub._model else T("not loaded yet", "henüz yüklenmedi"))
for note in prep.notes:
    st.caption(note)
with st.expander(T("Channel mapping", "Kanal eşlemesi")):
    f_col, s_col = T("file", "dosya"), T("standard", "standart")
    st.dataframe(pd.DataFrame([{f_col: k, s_col: v} for k, v in prep.matched.items()]
                              + [{f_col: k, s_col: T("— dropped", "— çıkarıldı")} for k in prep.dropped]), hide_index=True)

st.subheader(T("Windows", "Pencereler"))
c = st.columns(3)
window = c[0].select_slider(T("Window (s)", "Pencere (s)"), [2.0, 4.0, 8.0], value=4.0,
                            help=T("The model was pretrained on 8 s windows; the EEGMMIDB experiments use 4 s.",
                                   "Model 8 s pencerelerle ön eğitildi; EEGMMIDB deneyleri 4 s kullanıyor."))
step = c[1].select_slider(T("Step (s)", "Adım (s)"), [1.0, 2.0, 4.0, 8.0], value=window if window <= 8 else 4.0,
                          help=T("With step < window the windows overlap, and the decoding check is turned off.",
                                 "Adım < pencere ise pencereler örtüşür; o zaman çözümleme kontrolü kapalıdır."))
n_all = len(userdata.window_starts(raw, window, step))
max_w = c[2].number_input(T("Max windows", "En fazla pencere"), 1, max(n_all, 1), min(n_all, 150),
                          help=T("About 0.1-0.5 s per window on a CPU.", "CPU'da pencere başına ~0.1-0.5 s sürer."))

if st.button(T(f"Embed ({min(max_w, n_all)} windows)", f"Embed et ({min(max_w, n_all)} pencere)"), type="primary",
             disabled=n_all == 0):
    with st.spinner(T("Universal Brain is running…", "Universal Brain çalışıyor…")):
        st.session_state["your_eeg"] = dict(key=(up.name, up.size, window, step, max_w),
                                             res=userdata.embed(prep, window, step, int(max_w)))
if n_all == 0:
    st.warning(T(f"The recording is shorter than one {window:g} s window.", f"Kayıt bir {window:g} s pencereden kısa."))

state = st.session_state.get("your_eeg")
if not state or state["key"] != (up.name, up.size, window, step, max_w):
    st.caption(ub.license_note())
    st.stop()
res = state["res"]
glob, labels, starts = res["glob"], res["labels"], res["starts"]
shown = np.where(labels == "", T("(no annotation)", "(annotation yok)"), labels)

st.subheader(T("Embedding space", "Embedding uzayı"))
from sklearn.decomposition import PCA  # noqa: E402

xy = PCA(2).fit_transform(glob)
lab_col, start_col = T("label", "etiket"), T("start_s", "başlangıç_s")
df = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], lab_col: shown, start_col: starts})
c = st.columns(2)
with c[0]:
    fig = px.scatter(df, x="PC1", y="PC2", color=lab_col, hover_data=[start_col],
                     title=T("PCA (mean token per window)", "PCA (pencere başına ortalama token)"))
    ui.plot(ui.fig_layout(fig, 420), width="stretch")
with c[1]:
    g = glob / np.linalg.norm(glob, axis=1, keepdims=True)
    fig = go.Figure(go.Heatmap(z=g @ g.T, x=starts, y=starts, colorscale="Viridis", colorbar=dict(title="cos")))
    fig.update_layout(title=T("Cosine similarity between windows", "Pencereler arası kosinüs benzerliği"),
                      xaxis_title="s", yaxis_title="s")
    ui.plot(ui.fig_layout(fig, 420), width="stretch")

norms = np.linalg.norm(res["chan"].astype(np.float32), axis=2).mean(0)
fig = px.bar(x=res["channels"], y=norms, labels=dict(x=T("channel", "kanal"), y="‖embedding‖"),
             title=T("Mean embedding norm per channel", "Kanal başına ortalama embedding normu"))
ui.plot(ui.fig_layout(fig, 300), width="stretch")

st.subheader(T("Annotation decoding check", "Annotation çözümleme kontrolü"))
if step < window:
    st.info(T("Blocked cross-validation leaks too when windows overlap; set the step equal to the window for this check.",
              "Örtüşen pencerelerde bloklu çapraz doğrulama da sızdırır; bu kontrol için adımı pencereye eşitleyin."))
else:
    st.caption(T("Windows from one recording depend on each other in time. This check asks whether the embeddings "
                 "carry the annotation information (cross-validation over 5 contiguous time blocks + label "
                 "permutations). It makes no claim about generalising to another session or person.",
                 "Aynı kayıttan pencereler zamanca birbirine bağımlıdır. Bu kontrol, embedding'in annotation "
                 "bilgisini taşıyıp taşımadığına bakar (zamanda ardışık 5 blokla çapraz doğrulama + etiket "
                 "permütasyonu). Başka bir oturuma veya kişiye genelleme iddiası değildir."))
    if st.button(T("Run the check", "Kontrolü çalıştır")):
        with st.spinner(T("Logistic regression + 100 permutations…", "Lojistik regresyon + 100 permütasyon…")):
            out = userdata.blocked_decoding(glob, labels)
        if out is None:
            st.warning(T("Needs two annotation classes with at least 5 windows each.",
                         "En az 5 pencereli iki annotation sınıfı gerekiyor."))
        else:
            c = st.columns(3)
            with c[0]: ui.card(T("Balanced accuracy", "Dengeli doğruluk"), f"{out['balanced_accuracy']:.3f}",
                               T(f"chance {out['chance']:.3f}", f"şans {out['chance']:.3f}"))
            with c[1]: ui.card(T("Permutation mean", "Permütasyon ortalaması"), f"{out['null_mean']:.3f}",
                               T(f"{out['n_permutations']} permutations", f"{out['n_permutations']} permütasyon"))
            with c[2]: ui.card(T("p value", "p değeri"), f"{out['p_value']:.3f}",
                               " · ".join(f"{k}: {v}" for k, v in out["counts"].items()))

st.subheader(T("Download", "İndir"))
buf = io.BytesIO()
userdata.save_npz(buf, res, up.name)
c = st.columns(2)
c[0].download_button(T("Embeddings (.npz)", "Embedding'ler (.npz)"), buf.getvalue(), file_name=f"{up.name}.ub.npz")
table = pd.DataFrame(glob, columns=[f"d{i}" for i in range(glob.shape[1])])
table.insert(0, "label", labels)
table.insert(0, "start_s", starts)
c[1].download_button("Global embedding (.csv)", table.to_csv(index=False).encode(), file_name=f"{up.name}.ub.csv")
d = glob.shape[1]
st.caption(T(f"npz: glob (n, {d}), chan (n, channel, {d}), time (n, patch, {d}), starts, labels, channels · ",
             f"npz: glob (n, {d}), chan (n, kanal, {d}), time (n, yama, {d}), starts, labels, channels · ")
           + ub.license_note())
