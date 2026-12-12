import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cortex import data, experiment, snn, ub, ui

ui.hero("Neuromorphic Lab", "LIF nöronları, sinapslar, spike rasterleri ve Universal Brain'den SNN'e bilgi damıtma.")

tab_lif, tab_eeg, tab_distill = st.tabs(["LIF ağı (sentetik)", "Gerçek EEG → spike kodlama", "NeuroDistill (gerçek embedding)"])


def raster_figure(out, title):
    sp = out["spikes"]
    t_idx, n_idx = np.nonzero(sp)
    t_ms = t_idx * out["dt"]
    exc = n_idx < out["n_exc"]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.5, 0.3, 0.2], vertical_spacing=0.04,
                        subplot_titles=["Spike raster (uyarıcı turkuaz, baskılayıcı turuncu)",
                                        "Membran potansiyeli (ilk 3 nöron)", "Popülasyon hızı"])
    fig.add_trace(go.Scattergl(x=t_ms[exc], y=n_idx[exc], mode="markers", marker=dict(size=2, color="#4FD1C5")), 1, 1)
    fig.add_trace(go.Scattergl(x=t_ms[~exc], y=n_idx[~exc], mode="markers", marker=dict(size=2, color="#F6AD55")), 1, 1)
    t = np.arange(len(out["v"])) * out["dt"]
    for k in range(3):
        fig.add_trace(go.Scattergl(x=t, y=out["v"][:, k], mode="lines", line=dict(width=1)), 2, 1)
    bin_ms = 5
    b = int(bin_ms / out["dt"])
    pop = sp[: len(sp) // b * b].reshape(-1, b, sp.shape[1]).sum((1, 2)) / (sp.shape[1] * bin_ms * 1e-3)
    fig.add_trace(go.Scatter(x=np.arange(len(pop)) * bin_ms, y=pop, mode="lines", line=dict(color="#9F7AEA")), 3, 1)
    fig.update_yaxes(title_text="nöron", row=1, col=1)
    fig.update_yaxes(title_text="mV", row=2, col=1)
    fig.update_yaxes(title_text="Hz", row=3, col=1)
    fig.update_xaxes(title_text="zaman (ms)", row=3, col=1)
    fig.update_layout(showlegend=False, title=title)
    return fig


with tab_lif:
    st.markdown(ui.tag(ui.SYNTH), unsafe_allow_html=True)
    cc = st.columns(4)
    n_exc = cc[0].slider("Uyarıcı nöron", 10, 400, 80, 10)
    n_inh = cc[1].slider("Baskılayıcı nöron", 0, 100, 20, 5)
    rate = cc[2].slider("Poisson giriş hızı (Hz)", 1.0, 60.0, 15.0)
    t_ms = cc[3].slider("Süre (ms)", 100, 1000, 400, 50)
    cc = st.columns(4)
    w_in = cc[0].slider("Giriş ağırlığı (nA)", 0.1, 4.0, 1.2)
    w_exc = cc[1].slider("E ağırlığı (nA)", 0.0, 3.0, 0.6)
    w_inh = cc[2].slider("I ağırlığı (nA)", -8.0, 0.0, -2.5)
    tau_m = cc[3].slider("τ_m (ms)", 5.0, 50.0, 20.0)
    p = snn.LIFParams(tau_m=tau_m)
    out = snn.simulate_lif(n_exc, n_inh, t_ms, rate, w_in=w_in, w_exc=w_exc, w_inh=w_inh, p=p)
    c = st.columns(4)
    with c[0]: ui.card("Ort. ateşleme", f"{out['rates'].mean():.1f} Hz")
    with c[1]: ui.card("Sessiz nöron", f"{(out['rates'] == 0).mean():.0%}")
    with c[2]: ui.card("Toplam spike", f"{int(out['spikes'].sum())}")
    with c[3]: ui.card("~Sinaptik olay", f"{out['synaptic_events']:,}", "olay-tabanlı işlem tahmini")
    ui.plot(ui.fig_layout(raster_figure(out, "Seyrek E/I LIF ağı"), 720))
    st.latex(r"\tau_m \frac{dV}{dt} = -(V - V_{rest}) + R_m\,(I_{syn} + I_{bias}),\quad "
             r"\tau_{syn}\frac{dI_{syn}}{dt} = -I_{syn} + \sum_j w_j \sum_k \delta(t - t_j^k)")

with tab_eeg:
    st.markdown(ui.tag(ui.REAL) + ui.badge("NÖRONLAR SENTETİK", "synth"), unsafe_allow_html=True)
    elig = data.eligibility_table()
    cc = st.columns(4)
    subject = cc[0].selectbox("Katılımcı", elig[elig.eligible].subject.tolist(), format_func=data.subject_id)
    run = cc[1].selectbox("Koşu", list(data.MI_RUNS), format_func=lambda r: f"R{r:02d}")
    chs = cc[2].multiselect("Kanallar", data.channel_names(), default=["C3", "Cz", "C4"])
    thr = cc[3].slider("Delta eşiği (µV)", 2.0, 40.0, 10.0)

    @st.cache_data(max_entries=4)
    def segment(subject, run, chs):
        raw = data.read_raw(subject, run).pick(list(chs))
        raw.filter(1, 40, verbose="ERROR")
        ev = data.run_events(raw, run)
        o = float(ev[~ev.is_rest].onset.iloc[0])
        x = raw.get_data(tmin=o, tmax=o + 1.0) * 1e6
        return x, o, ev[~ev.is_rest].code.iloc[0]

    if chs:
        x, onset, code = segment(subject, run, tuple(chs))
        enc = snn.delta_encode(x, thr)  # (samples @160 Hz, 2*ch)
        dt = 0.1
        rep = int((1000 / data.SFREQ) / dt)
        inp = np.repeat(enc, rep, axis=0)  # hold each sample for 6.25 ms at 0.1 ms resolution
        inp_spk = np.zeros_like(inp)
        inp_spk[::rep] = inp[::rep]  # one spike per event
        out = snn.simulate_lif(60, 15, len(inp_spk) * dt, input_spikes=inp_spk, w_in=4.0, p=snn.LIFParams(dt=dt))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=["Gerçek EEG (1–40 Hz)", "Delta kodlu spike'lar (UP/DOWN)"])
        t = np.arange(x.shape[1]) / data.SFREQ * 1000
        for k, c_ in enumerate(chs):
            fig.add_trace(go.Scatter(x=t, y=x[k], name=c_, mode="lines", line=dict(width=1)), 1, 1)
        ti, ni = np.nonzero(enc)
        fig.add_trace(go.Scatter(x=ti / data.SFREQ * 1000, y=ni, mode="markers", marker=dict(size=4, color="#F6AD55"),
                                 showlegend=False), 2, 1)
        fig.update_yaxes(title_text="µV", row=1)
        fig.update_yaxes(title_text="giriş", row=2)
        fig.update_xaxes(title_text="ms (ipucundan sonra)", row=2)
        ui.plot(ui.fig_layout(fig, 460, title=f"{data.subject_id(subject)} R{run:02d} {code} @ {onset:.1f}s"))
        c = st.columns(3)
        with c[0]: ui.card("Giriş spike", f"{int(enc.sum())}", f"{len(chs)} kanal × 2 polarite, 1 s")
        with c[1]: ui.card("Sıkıştırma", f"{enc.sum() / x.size:.2f}", "spike / örnek")
        with c[2]: ui.card("LIF ort. hız", f"{out['rates'].mean():.1f} Hz")
        ui.plot(ui.fig_layout(raster_figure(out, "Gerçek EEG spike'larıyla sürülen LIF ağı"), 620))

with tab_distill:
    st.markdown(ui.tag(ui.REAL) + ui.badge("PROTOTİP", "plan"), unsafe_allow_html=True)
    runs = experiment.list_runs()
    if not runs or not any("UB+MLP" in experiment.load_run(r)["result"]["models"] for r in runs):
        st.info("Öğretmen model (UB+MLP) için önce pilot deneyi çalıştırın.")
        st.stop()
    R = experiment.load_run(runs[0])
    res = R["result"]
    st.markdown("Öğretmen: **UB+MLP** (katılımcı-bağımsız kat modeli). Öğrenci: 768 → *N* LIF → 4 LIF, "
                "girdi sabit akım olarak *T* adım verilir, sınıf = çıkış spike sayısı. Kayıp = α·KD + (1−α)·CE. "
                "Değerlendirme, öğretmenle aynı kattaki **görülmemiş test katılımcıları** üzerindedir.")
    cc = st.columns(5)
    fold = cc[0].selectbox("Kat", sorted(R["folds"].query("scheme=='cross' and task=='4class'").fold.unique()))
    hidden = cc[1].select_slider("Gizli LIF nöron", [32, 64, 128, 256, 512], value=128)
    steps = cc[2].select_slider("Zaman adımı T", [4, 8, 16, 32], value=16)
    alpha = cc[3].slider("α (KD ağırlığı)", 0.0, 1.0, 0.5)
    epochs = cc[4].slider("Epoch", 10, 150, 60, 10)
    if not (experiment.paths.STUDIO / res["model_dir"]).is_dir():
        from cortex import robot

        st.info(robot.MISSING_MODELS)
    elif st.button("Damıtmayı eğit", type="primary"):
        import joblib

        from cortex.experiment import cross_folds

        fmap = {f: (tr, va, te) for f, tr, va, te in cross_folds(res["subjects"], res["k_folds"])}
        tr, va, te = fmap[int(fold)]
        teacher = joblib.load(experiment.paths.STUDIO / res["model_dir"] / f"cross_4class_UB_MLP_fold{int(fold)}.joblib")

        def xy(subs):
            Xs, ys = [], []
            for s in subs:
                e = ub.load_embeddings(s)
                keep = ~e["meta"].is_rest.astype(bool).to_numpy()
                Xs.append(e["glob"][keep])
                ys.append(e["meta"].label.astype(int).to_numpy()[keep])
            return np.concatenate(Xs), np.concatenate(ys)

        Xtr, ytr = xy(tr + va)
        Xte, yte = xy(te)
        prog = st.progress(0.0, "eğitiliyor…")
        out = snn.distill(Xtr, ytr, teacher.predict_proba(Xtr), Xte, yte, teacher.classes_, hidden=hidden, steps=steps,
                          epochs=epochs, alpha=alpha, log=lambda ep, l: prog.progress(ep / epochs, f"epoch {ep} · kayıp {l:.3f}"))
        prog.empty()
        t_acc = (teacher.predict(Xte) == yte).mean()
        hist = st.session_state.setdefault("distill_hist", [])
        hist.append(dict(kat=int(fold), gizli=hidden, T=steps, alpha=alpha, epoch=epochs, snn_acc=out["accuracy"],
                         öğretmen_acc=t_acc, parametre=out["params"], spike_oranı=out["hidden_spike_rate"],
                         synop=out["synops_per_trial"], gecikme_ms=out["latency_ms"], eğitim_s=out["train_seconds"]))
        c = st.columns(5)
        with c[0]: ui.card("SNN doğruluk", f"{out['accuracy']:.3f}", f"test: {', '.join(map(data.subject_id, te))}")
        with c[1]: ui.card("Öğretmen (UB+MLP)", f"{t_acc:.3f}", "aynı test denemeleri")
        with c[2]: ui.card("Parametre", f"{out['params']:,}")
        with c[3]: ui.card("Gizli spike oranı", f"{out['hidden_spike_rate']:.2f}", "spike / nöron / adım")
        with c[4]: ui.card("Spike-tabanlı SynOp", f"{out['synops_per_trial']:.0f}", f"+ {out['dense_macs_input']:,} yoğun MAC (giriş)")
        fig = go.Figure(go.Scatter(y=out["loss_history"], mode="lines"))
        ui.plot(ui.fig_layout(fig, 260, title="Eğitim kaybı", xaxis_title="epoch"))
    if st.session_state.get("distill_hist"):
        st.dataframe(pd.DataFrame(st.session_state.distill_hist).round(4), hide_index=True)
        st.caption("Şans düzeyi 0.25. Bu tablo oturum içi deneme kaydıdır; Universal Brain encoder'ı hâlâ "
                   "öğrencinin girdisini üretir — tam nöromorfik hat için encoder'ın da damıtılması gerekir (NeuroDistill).")
