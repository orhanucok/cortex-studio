import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cortex import data, experiment, paths, spectral, ub, ui
from cortex.i18n import T

ui.hero("Universal Brain Lab", T("Embedding extraction and representation analysis with Universal Brain.",
                                "Universal Brain ile embedding çıkarımı ve temsil analizi."), [ui.REAL])
st.caption(ub.license_note())

tab_live, tab_repr, tab_chan = st.tabs([T("Live embedding", "Canlı embedding"), T("Representation space (PCA / UMAP)", "Temsil uzayı (PCA / UMAP)"),
                                       T("Channel & RSA analysis", "Kanal & RSA analizi")])


@st.cache_resource(show_spinner=T("Loading Universal Brain…", "Universal Brain yükleniyor…"))
def model():
    return ub.get_model()


@st.cache_data(show_spinner=False)
def _elig():
    return data.eligibility_table()


with tab_live:
    elig = _elig()
    cc = st.columns(4)
    source = cc[0].radio(T("Source", "Kaynak"), ["EEGMMIDB", "MNE"],
                         format_func=lambda k: k if k == "EEGMMIDB" else T("MNE Sample (EEG, 60 channels)", "MNE Sample (EEG 60 kanal)"))
    if source == "EEGMMIDB":
        subject = cc[1].selectbox(T("Subject", "Katılımcı"), elig[elig.eligible.astype(bool)].subject.tolist(), format_func=data.subject_id)
        runs = [r for r in range(1, 15) if data.edf_path(subject, r).is_file()]
        run = cc[2].selectbox(T("Run", "Koşu"), runs, index=runs.index(4) if 4 in runs else 0, format_func=lambda r: f"R{r:02d}")
        raw = data.read_raw(subject, run)
        ev = data.run_events(raw, run)
        opts = [f"{r.onset:.1f}s · {r.code}" for r in ev.itertuples()] or ["0.0s"]
        pick = cc[3].selectbox(T("Window start (event)", "Pencere başlangıcı (olay)"), opts)
        start = float(pick.split("s")[0])
    else:
        import mne

        f = paths.MNE_SAMPLE / "MEG" / "sample" / "sample_audvis_raw.fif"
        if not f.is_file():
            st.error(T(f"MNE sample data not found: {f} (download: `python -c \"import mne; mne.datasets.sample.data_path()\"`, 1.6 GB)",
                       f"MNE sample bulunamadı: {f}"))
            st.stop()
        raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR").pick("eeg")
        start = cc[1].number_input(T("Start (s)", "Başlangıç (s)"), 0.0, float(raw.times[-1] - 8), 10.0, 1.0)
    duration = st.select_slider(T("Window length (s)", "Pencere süresi (s)"), [2.0, 4.0, 8.0], value=4.0)
    if st.button(T("Extract embedding", "Embedding çıkar"), type="primary"):
        m = model()
        t = time.perf_counter()
        tok = ub.embed_raw(raw, [start], duration)[0]  # (C, T, 768)
        st.session_state["live_tok"] = (tok, raw.ch_names, time.perf_counter() - t, m.device, start, duration)
    if "live_tok" in st.session_state:
        tok, chs, sec, dev, s0, d0 = st.session_state["live_tok"]
        c = st.columns(4)
        with c[0]: ui.card(T("Token tensor", "Token tensörü"), f"{tok.shape[0]}×{tok.shape[1]}×{tok.shape[2]}",
                             T("channel × 0.5 s patch × dim", "kanal × 0.5 s yama × boyut"))
        with c[1]: ui.card(T("Time", "Süre"), f"{sec:.2f} s", T(f"device: {dev} (preprocessing + encoder)", f"cihaz: {dev} (ön işlem + encoder)"))
        with c[2]: ui.card(T("Window", "Pencere"), f"{s0:.1f}–{s0 + d0:.1f} s")
        with c[3]: ui.card(T("Mean vector", "Ortalama vektör"), "768-D", f"‖v‖ = {np.linalg.norm(tok.mean((0, 1))):.2f}")
        norms = np.linalg.norm(tok, axis=-1)
        fig = go.Figure(go.Heatmap(z=norms, x=[f"{0.5 * i:.1f}s" for i in range(tok.shape[1])], y=chs,
                                   colorscale="Magma", colorbar=dict(title="‖token‖")))
        fig.update_layout(title=T("Token norms (channel × time patch)", "Token normları (kanal × zaman yaması)"), yaxis=dict(autorange="reversed"))
        cA, cB = st.columns(2)
        with cA:
            ui.plot(ui.fig_layout(fig, 620))
        flat = tok.reshape(-1, tok.shape[-1])
        sub = flat[:: max(1, len(flat) // 256)]
        fig = go.Figure(go.Heatmap(z=sub[:, :128], colorscale="RdBu_r", zmid=0, colorbar=dict(title=T("value", "değer"))))
        fig.update_layout(title=T("Tokens × first 128 dims (subsampled)", "Token × ilk 128 boyut (alt örneklenmiş)"),
                          xaxis_title=T("dim", "boyut"), yaxis_title="token")
        with cB:
            ui.plot(ui.fig_layout(fig, 620))
        pca = PCA(3).fit(flat)
        proj = pca.transform(flat).reshape(tok.shape[0], tok.shape[1], 3)
        ch_col, patch_col = T("channel", "kanal"), T("patch", "yama")
        df = pd.DataFrame({"PC1": proj[..., 0].ravel(), "PC2": proj[..., 1].ravel(),
                           ch_col: np.repeat(chs, tok.shape[1]), patch_col: np.tile(np.arange(tok.shape[1]), tok.shape[0])})
        ev_ = pca.explained_variance_ratio_[:2].sum()
        fig = px.scatter(df, x="PC1", y="PC2", color=patch_col, hover_data=[ch_col], color_continuous_scale="Viridis",
                         title=T(f"Within-window token PCA (explained variance {ev_:.0%})",
                                 f"Pencere içi token PCA (açıklanan varyans {ev_:.0%})"))
        ui.plot(ui.fig_layout(fig, 420))

with tab_repr:
    cached = ub.cached_subjects()
    if not cached:
        st.info(T("No cached embeddings: `python scripts/embed.py --n 10`", "Önbellekte embedding yok: `python scripts/embed.py --n 10`"))
    else:
        cc = st.columns([3, 1, 1, 1])
        subs = cc[0].multiselect(T("Subjects (cached)", "Katılımcılar (önbellek)"), cached, default=cached[: min(5, len(cached))],
                                 format_func=data.subject_id)
        method = cc[1].radio(T("Method", "Yöntem"), ["PCA", "UMAP"])
        cls_col, sub_col, run_col, trial_col = T("class", "sınıf"), T("subject", "katılımcı"), T("run", "koşu"), T("trial", "deneme")
        color_by = cc[2].radio(T("Colour", "Renk"), [cls_col, sub_col, run_col])
        rest = cc[3].checkbox(T("Include rest (T0)", "Dinlenme (T0) dahil"), False)
        center = st.checkbox(T("Subtract each subject's mean (reduces subject identity)",
                                 "Katılımcı ortalamasını çıkar (katılımcı kimliği etkisini azaltır)"), False)

        @st.cache_data(show_spinner=T("Computing the embedding space…", "Gömme uzayı hesaplanıyor…"))
        def project(subs, method, rest, center):
            Xs, metas = [], []
            for s in subs:
                e = ub.load_embeddings(s)
                m = e["meta"]
                keep = np.ones(len(m), bool) if rest else ~m.is_rest.astype(bool).to_numpy()
                X = e["glob"][keep]
                if center:
                    X = X - X.mean(0)
                Xs.append(X)
                metas.append(m[keep])
            X = np.concatenate(Xs)
            meta = pd.concat(metas, ignore_index=True)
            Xz = StandardScaler().fit_transform(X)
            if method == "PCA":
                Y = PCA(2, random_state=0).fit_transform(Xz)
            else:
                import umap

                Y = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(Xz)
            lab = np.where(meta.is_rest.astype(bool), "rest",
                           [data.CLASS_NAMES[int(l)] if int(l) >= 0 else "rest" for l in meta.label])
            sil_cls = silhouette_score(Xz, lab) if len(set(lab)) > 1 else float("nan")
            sil_sub = silhouette_score(Xz, meta.subject) if meta.subject.nunique() > 1 else float("nan")
            return Y, meta, lab, sil_cls, sil_sub

        if subs:
            Y, meta, lab, sil_cls, sil_sub = project(tuple(subs), method, rest, center)
            df = pd.DataFrame({"x": Y[:, 0], "y": Y[:, 1], cls_col: [data.CLASS_TR[l] for l in lab],
                               sub_col: meta.subject.map(data.subject_id), run_col: meta.run.map(lambda r: f"R{int(r):02d}"),
                               trial_col: meta.trial_id})
            cmap = {data.CLASS_TR[k]: v for k, v in ui.CLASS_COLORS.items()}
            fig = px.scatter(df, x="x", y="y", color=color_by, hover_data=[trial_col, sub_col, cls_col],
                             color_discrete_map=cmap if color_by == cls_col else None, opacity=0.8)
            fig.update_traces(marker=dict(size=6))
            ui.plot(ui.fig_layout(fig, 560, title=T(f"{method} · 768-D mean token (n={len(df)})", f"{method} · 768-B ortalama token (n={len(df)})")))
            c = st.columns(2)
            with c[0]: ui.card(T("Silhouette (class)", "Siluet (sınıf)"), f"{sil_cls:.3f}", T("-1…1; >0: classes separate", "-1…1; >0 sınıflar ayrışıyor"))
            with c[1]: ui.card(T("Silhouette (subject)", "Siluet (katılımcı)"), f"{sil_sub:.3f}",
                                     T("high: the representation carries subject identity", "yüksekse temsil katılımcı kimliğini taşıyor"))
            st.caption(T("Descriptive analysis, not a classification result. See Motor Decoder for decoding performance.",
                          "Betimleyici analizdir, sınıflandırma sonucu değildir. Sınıflandırma başarımı için Motor Decoder'a bakın."))

with tab_chan:
    cached = ub.cached_subjects()
    if not cached:
        st.info(T("No cached embeddings.", "Önbellekte embedding yok."))
    else:
        subject = st.selectbox(T("Subject", "Katılımcı"), cached, format_func=data.subject_id, key="chan_sub")
        task = st.radio(T("Task", "Görev"), list(experiment.TASKS), format_func=experiment.TASK_TR.get, horizontal=True)

        @st.cache_data(show_spinner=T("Per-channel cross-validation (by run)…", "Kanal başına çapraz doğrulama (koşu-bazlı)…"))
        def channel_decodability(subject, task):
            e = ub.load_embeddings(subject)
            m = e["meta"]
            keep = m.label.astype(int).isin(experiment.TASKS[task]).to_numpy()
            Xc, y = e["chan"][keep].astype(np.float32), m.label.astype(int).to_numpy()[keep]
            pair = m.run[keep].map({r: i for i, p in enumerate(experiment.RUN_PAIRS) for r in p}).to_numpy()
            acc = np.zeros(Xc.shape[1])
            for ch in range(Xc.shape[1]):
                sc = []
                for tp in range(3):
                    tr, te = pair != tp, pair == tp
                    clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=100.0, max_iter=2000))
                    clf.fit(Xc[tr, ch], y[tr])
                    sc.append((clf.predict(Xc[te, ch]) == y[te]).mean())
                acc[ch] = np.mean(sc)
            means = np.stack([e["glob"][m.label.astype(int).to_numpy() == k].mean(0) for k in range(4)]
                             + [e["glob"][m.is_rest.astype(bool).to_numpy()].mean(0)])
            mz = means - means.mean(0)
            rsa = (mz @ mz.T) / np.outer(np.linalg.norm(mz, axis=1), np.linalg.norm(mz, axis=1))
            return acc, rsa, info_ch(e)

        def info_ch(e):
            return e["info"]["channels"]

        acc, rsa, chs = channel_decodability(subject, task)
        pos = data.channel_positions().set_index("ch").loc[chs]
        gx, gy, gz, r = spectral.interpolate_scalp(pos.tx, pos.ty, acc)
        fig = go.Figure(go.Contour(x=gx, y=gy, z=gz, colorscale="Viridis", line_width=0, colorbar=dict(title="acc")))
        fig.add_trace(go.Scatter(x=pos.tx, y=pos.ty, mode="markers+text", text=chs, textfont=dict(size=8),
                                 marker=dict(size=4, color="white"), hovertext=[f"{c}: {a:.2f}" for c, a in zip(chs, acc)]))
        fig.update_layout(xaxis=dict(visible=False, scaleanchor="y"), yaxis=dict(visible=False), showlegend=False,
                          title=T(f"Single-channel UB embedding accuracy (chance {1 / len(experiment.TASKS[task]):.2f})",
                                  f"Tek-kanal UB embedding doğruluğu (şans {1 / len(experiment.TASKS[task]):.2f})"))
        c1, c2 = st.columns([3, 2])
        with c1:
            ui.plot(ui.fig_layout(fig, 520))
        names = [data.CLASS_TR[c] for c in data.CLASS_NAMES] + [T("Rest", "Dinlenme")]
        fig = go.Figure(go.Heatmap(z=rsa, x=names, y=names, colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
                                   text=np.round(rsa, 2), texttemplate="%{text}"))
        fig.update_layout(title=T("RSA: cosine similarity of class-mean embeddings (centred)",
                                  "RSA: sınıf ortalaması embedding kosinüs benzerliği (merkezlenmiş)"))
        with c2:
            ui.plot(ui.fig_layout(fig, 520))
        acc_col = T("accuracy", "doğruluk")
        top = pd.DataFrame({T("channel", "kanal"): chs, acc_col: acc}).sort_values(acc_col, ascending=False).head(10)
        st.dataframe(top.round(3), hide_index=True)
        st.caption(T("A separate logistic regression on each channel's 768-D embedding (time average), with 3-fold "
                     "cross-validation over run pairs (never train and test on the same run). High accuracy on frontal "
                     "channels can point to an eye-movement (EOG) confound.",
                     "Her kanalın 768-B embedding'i (zaman ortalaması) ile ayrı bir lojistik regresyon; koşu çiftleri "
                     "arasında 3 katlı çapraz doğrulama (aynı koşudan eğitim ve test yok). Ön kanallarda yüksek doğruluk, "
                     "göz hareketi (EOG) karışıklığına işaret edebilir."))
