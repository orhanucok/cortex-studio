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

ui.hero("Universal Brain Lab", "Yerel Universal Brain Base ile embedding çıkarımı ve temsil analizi.", [ui.REAL])
st.caption(ub.LICENSE_NOTE)

tab_live, tab_repr, tab_chan = st.tabs(["Canlı embedding", "Temsil uzayı (PCA / UMAP)", "Kanal & RSA analizi"])


@st.cache_resource(show_spinner="Universal Brain Base yükleniyor (yerel ağırlıklar)…")
def model():
    return ub.get_model()


@st.cache_data(show_spinner=False)
def _elig():
    return data.eligibility_table()


with tab_live:
    elig = _elig()
    cc = st.columns(4)
    source = cc[0].radio("Kaynak", ["EEGMMIDB", "MNE Sample (EEG 60 kanal)"])
    if source == "EEGMMIDB":
        subject = cc[1].selectbox("Katılımcı", elig[elig.eligible].subject.tolist(), format_func=data.subject_id)
        run = cc[2].selectbox("Koşu", list(range(1, 15)), index=3, format_func=lambda r: f"R{r:02d}")
        raw = data.read_raw(subject, run)
        ev = data.run_events(raw, run)
        opts = [f"{r.onset:.1f}s · {r.code}" for r in ev.itertuples()] or ["0.0s"]
        pick = cc[3].selectbox("Pencere başlangıcı (olay)", opts)
        start = float(pick.split("s")[0])
    else:
        import mne

        f = paths.MNE_SAMPLE / "MEG" / "sample" / "sample_audvis_raw.fif"
        if not f.is_file():
            st.error(f"MNE sample bulunamadı: {f}")
            st.stop()
        raw = mne.io.read_raw_fif(f, preload=True, verbose="ERROR").pick("eeg")
        start = cc[1].number_input("Başlangıç (s)", 0.0, float(raw.times[-1] - 8), 10.0, 1.0)
    duration = st.select_slider("Pencere süresi (s)", [2.0, 4.0, 8.0], value=4.0)
    if st.button("Embedding çıkar", type="primary"):
        m = model()
        t = time.perf_counter()
        tok = ub.embed_raw(raw, [start], duration)[0]  # (C, T, 768)
        st.session_state["live_tok"] = (tok, raw.ch_names, time.perf_counter() - t, m.device, start, duration)
    if "live_tok" in st.session_state:
        tok, chs, sec, dev, s0, d0 = st.session_state["live_tok"]
        c = st.columns(4)
        with c[0]: ui.card("Token tensörü", f"{tok.shape[0]}×{tok.shape[1]}×{tok.shape[2]}", "kanal × 0.5 s yama × boyut")
        with c[1]: ui.card("Süre", f"{sec:.2f} s", f"cihaz: {dev} (ön işlem + encoder)")
        with c[2]: ui.card("Pencere", f"{s0:.1f}–{s0 + d0:.1f} s")
        with c[3]: ui.card("Ortalama vektör", "768-B", f"‖v‖ = {np.linalg.norm(tok.mean((0, 1))):.2f}")
        norms = np.linalg.norm(tok, axis=-1)
        fig = go.Figure(go.Heatmap(z=norms, x=[f"{0.5 * i:.1f}s" for i in range(tok.shape[1])], y=chs,
                                   colorscale="Magma", colorbar=dict(title="‖token‖")))
        fig.update_layout(title="Token normları (kanal × zaman yaması)", yaxis=dict(autorange="reversed"))
        cA, cB = st.columns(2)
        with cA:
            ui.plot(ui.fig_layout(fig, 620))
        flat = tok.reshape(-1, tok.shape[-1])
        sub = flat[:: max(1, len(flat) // 256)]
        fig = go.Figure(go.Heatmap(z=sub[:, :128], colorscale="RdBu_r", zmid=0, colorbar=dict(title="değer")))
        fig.update_layout(title="Token × ilk 128 boyut (alt örneklenmiş)", xaxis_title="boyut", yaxis_title="token")
        with cB:
            ui.plot(ui.fig_layout(fig, 620))
        pca = PCA(3).fit(flat)
        proj = pca.transform(flat).reshape(tok.shape[0], tok.shape[1], 3)
        df = pd.DataFrame(dict(PC1=proj[..., 0].ravel(), PC2=proj[..., 1].ravel(),
                               kanal=np.repeat(chs, tok.shape[1]), yama=np.tile(np.arange(tok.shape[1]), tok.shape[0])))
        fig = px.scatter(df, x="PC1", y="PC2", color="yama", hover_data=["kanal"], color_continuous_scale="Viridis",
                         title=f"Pencere içi token PCA (açıklanan varyans {pca.explained_variance_ratio_[:2].sum():.0%})")
        ui.plot(ui.fig_layout(fig, 420))

with tab_repr:
    cached = ub.cached_subjects()
    if not cached:
        st.info("Önbellekte embedding yok: `python scripts/embed.py --n 10`")
    else:
        cc = st.columns([3, 1, 1, 1])
        subs = cc[0].multiselect("Katılımcılar (önbellek)", cached, default=cached[: min(5, len(cached))],
                                 format_func=data.subject_id)
        method = cc[1].radio("Yöntem", ["PCA", "UMAP"])
        color_by = cc[2].radio("Renk", ["sınıf", "katılımcı", "koşu"])
        rest = cc[3].checkbox("Dinlenme (T0) dahil", False)
        center = st.checkbox("Katılımcı ortalamasını çıkar (katılımcı kimliği etkisini azaltır)", False)

        @st.cache_data(show_spinner="Gömme uzayı hesaplanıyor…")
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
            df = pd.DataFrame(dict(x=Y[:, 0], y=Y[:, 1], sınıf=[data.CLASS_TR[l] for l in lab],
                                   katılımcı=meta.subject.map(data.subject_id), koşu=meta.run.map(lambda r: f"R{int(r):02d}"),
                                   deneme=meta.trial_id))
            cmap = {data.CLASS_TR[k]: v for k, v in ui.CLASS_COLORS.items()}
            fig = px.scatter(df, x="x", y="y", color=color_by, hover_data=["deneme", "katılımcı", "sınıf"],
                             color_discrete_map=cmap if color_by == "sınıf" else None, opacity=0.8)
            fig.update_traces(marker=dict(size=6))
            ui.plot(ui.fig_layout(fig, 560, title=f"{method} · 768-B ortalama token (n={len(df)})"))
            c = st.columns(2)
            with c[0]: ui.card("Siluet (sınıf)", f"{sil_cls:.3f}", "-1…1; >0 sınıflar ayrışıyor")
            with c[1]: ui.card("Siluet (katılımcı)", f"{sil_sub:.3f}", "yüksekse temsil katılımcı kimliğini taşıyor")
            st.caption("Betimleyici analizdir, sınıflandırma sonucu değildir. Sınıflandırma başarımı için Motor Decoder'a bakın.")

with tab_chan:
    cached = ub.cached_subjects()
    if not cached:
        st.info("Önbellekte embedding yok.")
    else:
        subject = st.selectbox("Katılımcı", cached, format_func=data.subject_id, key="chan_sub")
        task = st.radio("Görev", list(experiment.TASKS), format_func=experiment.TASK_TR.get, horizontal=True)

        @st.cache_data(show_spinner="Kanal başına çapraz doğrulama (koşu-bazlı)…")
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
                          title=f"Tek-kanal UB embedding doğruluğu (şans {1 / len(experiment.TASKS[task]):.2f})")
        c1, c2 = st.columns([3, 2])
        with c1:
            ui.plot(ui.fig_layout(fig, 520))
        names = [data.CLASS_TR[c] for c in data.CLASS_NAMES] + ["Dinlenme"]
        fig = go.Figure(go.Heatmap(z=rsa, x=names, y=names, colorscale="RdBu_r", zmid=0, zmin=-1, zmax=1,
                                   text=np.round(rsa, 2), texttemplate="%{text}"))
        fig.update_layout(title="RSA: sınıf ortalaması embedding kosinüs benzerliği (merkezlenmiş)")
        with c2:
            ui.plot(ui.fig_layout(fig, 520))
        top = pd.DataFrame(dict(kanal=chs, doğruluk=acc)).sort_values("doğruluk", ascending=False).head(10)
        st.dataframe(top.round(3), hide_index=True)
        st.caption("Her kanalın 768-B embedding'i (zaman ortalaması) ile ayrı bir lojistik regresyon; koşu çiftleri "
                   "arasında 3 katlı çapraz doğrulama (aynı koşudan eğitim ve test yok). Ön kanallarda yüksek doğruluk, "
                   "göz hareketi (EOG) karışıklığına işaret edebilir.")
