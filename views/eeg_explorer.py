import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cortex import data, spectral, ui
from cortex.i18n import T

ui.hero("EEG Explorer", T("PhysioNet EEGMMIDB recordings: 64 channels, event labels, time range and frequency analysis.",
                         "PhysioNet EEGMMIDB kayıtları: 64 kanal, olay etiketleri, zaman aralığı ve frekans analizi."),
        [ui.REAL])


@st.cache_data(show_spinner=False)
def _elig():
    return data.eligibility_table()


@st.cache_data(max_entries=6, show_spinner=T("Reading EDF…", "EDF okunuyor…"))
def load(subject, run, lo, hi, notch):
    raw = data.read_raw(subject, run)
    if notch:
        raw.notch_filter([60.0], verbose="ERROR")
    if lo or hi:
        raw.filter(lo or None, hi or None, verbose="ERROR")
    ev = data.run_events(raw, run)
    return raw.get_data().astype(np.float32), raw.ch_names, raw.info["sfreq"], ev


elig = _elig()
with st.sidebar:
    st.markdown(T("#### Recording", "#### Kayıt"))
    only_ok = st.toggle(T("Eligible subjects only", "Yalnızca uygun katılımcılar"), True)
    subs = elig[elig.eligible.astype(bool)].subject.tolist() if only_ok else elig.subject.tolist()
    subject = st.selectbox(T("Subject", "Katılımcı"), subs, format_func=data.subject_id)
    runs = [r for r in range(1, 15) if data.edf_path(subject, r).is_file()]  # setup may skip runs
    run = st.selectbox(T("Run", "Koşu (run)"), runs, index=runs.index(4) if 4 in runs else 0,
                       format_func=lambda r: f"R{r:02d} · {data.run_description(r)}")
    st.markdown(T("#### Filter", "#### Filtre"))
    band = st.select_slider(T("Band-pass (Hz)", "Bant geçiren (Hz)"), options=[0, 0.5, 1, 4, 8, 13, 30, 40, 45, 60, 79],
                            value=(1, 40))
    notch = st.checkbox(T("60 Hz notch", "60 Hz çentik"), False)

X, chs, sf, ev = load(subject, run, band[0], band[1] if band[1] < 79 else 0, notch)
dur = X.shape[1] / sf

c = st.columns(5)
with c[0]: ui.card(T("Subject", "Katılımcı"), data.subject_id(subject))
with c[1]: ui.card(T("Run", "Koşu"), f"R{run:02d}", data.run_description(run))
with c[2]: ui.card(T("Duration", "Süre"), f"{dur:.1f} s", f"{sf:.0f} Hz")
with c[3]: ui.card(T("Channels", "Kanal"), str(len(chs)), T("standard 10-05 names", "standart 10-05 adları"))
with c[4]:
    n_task = int((~ev.is_rest).sum()) if len(ev) else 0
    ui.card(T("Events", "Olay"), f"{len(ev)}", T(f"{n_task} task · {len(ev) - n_task} rest", f"{n_task} görev · {len(ev) - n_task} dinlenme"))

tab_sig, tab_psd, tab_ev = st.tabs([T("Signals", "Sinyaller"), T("Frequency analysis", "Frekans analizi"), T("Events", "Olaylar")])

with tab_sig:
    cc = st.columns([2, 2, 1])
    t0, t1 = cc[0].slider(T("Time range (s)", "Zaman aralığı (s)"), 0.0, float(dur), (0.0, min(10.0, dur)), step=0.5)
    group = cc[1].multiselect(T("Channels", "Kanallar"), chs, default=[c for c in chs if c in
                              ("FC3", "FCz", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CPz", "CP4",
                               "Fp1", "Fp2", "O1", "Oz", "O2")])
    if cc[2].button(T("All 64 channels", "Tüm 64 kanal")):
        group = chs
    sel = [chs.index(c) for c in group] or list(range(len(chs)))
    i0, i1 = int(t0 * sf), int(t1 * sf)
    seg = X[sel, i0:i1] * 1e6
    t = np.arange(i0, i1) / sf
    step = max(float(np.percentile(np.abs(seg), 99)) * 1.6, 1.0)
    fig = go.Figure()
    for k, ci in enumerate(sel):
        fig.add_trace(go.Scattergl(x=t, y=seg[k] - k * step, mode="lines", name=chs[ci],
                                   line=dict(width=0.8, color=ui.COLORS[k % 3 if len(sel) > 20 else k % len(ui.COLORS)]),
                                   hovertemplate=f"{chs[ci]}<br>%{{x:.2f}} s<extra></extra>"))
    for _, e in ev.iterrows():
        if e.onset + e.duration < t0 or e.onset > t1:
            continue
        label = "rest" if e.is_rest else (data.CLASS_NAMES[e.label] if run in data.MI_RUNS else e.code)
        color = ui.CLASS_COLORS.get(label, "#A0AEC0")
        fig.add_vrect(x0=max(e.onset, t0), x1=min(e.onset + e.duration, t1), fillcolor=color, opacity=0.07, line_width=0)
        fig.add_annotation(x=max(e.onset, t0), y=step * 0.9, text=f"{e.code} {data.CLASS_TR.get(label, '')}",
                           showarrow=False, xanchor="left", font=dict(size=10, color=color))
    fig.update_yaxes(tickvals=[-k * step for k in range(len(sel))], ticktext=[chs[i] for i in sel], showgrid=False)
    fig.update_layout(showlegend=False, xaxis_title=T("Time (s)", "Zaman (s)"))
    ui.plot(ui.fig_layout(fig, height=max(420, 22 * len(sel) + 80)))
    st.caption(T(f"Scale: {step:.0f} µV between channels. Coloured bands are PhysioNet event labels (T0 rest, T1/T2 task).",
                  f"Ölçek: kanallar arası {step:.0f} µV. Renkli bantlar PhysioNet olay etiketleridir (T0 dinlenme, T1/T2 görev)."))

with tab_psd:
    cc = st.columns([1, 1, 2])
    chan = cc[0].multiselect(T("PSD channels", "PSD kanalları"), chs, default=["C3", "Cz", "C4"], key="psd_ch")
    cond = cc[1].radio(T("Segment", "Bölüm"), ["range", "events"],
                       format_func=lambda k: T("Selected time range", "Seçili zaman aralığı") if k == "range"
                       else T("By condition (events)", "Koşulara göre (olaylar)"))
    if cond == "range":
        f, p = spectral.psd(X[:, i0:i1], sf)
        fig = go.Figure()
        for c_ in chan:
            fig.add_trace(go.Scatter(x=f, y=10 * np.log10(p[chs.index(c_)] * 1e12), name=c_))
        fig.update_layout(xaxis_title=T("Frequency (Hz)", "Frekans (Hz)"), yaxis_title=T("Power (dB µV²/Hz)", "Güç (dB µV²/Hz)"))
        ui.plot(ui.fig_layout(fig, 380))
    else:
        if not len(ev):
            st.info(T("No events in this run.", "Bu koşuda olay yok."))
        else:
            fig = make_subplots(rows=1, cols=max(len(chan), 1), subplot_titles=chan, shared_yaxes=True)
            n = int(data.WINDOW_S * sf)
            for code in sorted(ev.code.unique()):
                rows = ev[(ev.code == code) & ev.complete]
                segs = np.stack([X[:, int(o * sf): int(o * sf) + n] for o in rows.onset])
                f, p = spectral.psd(segs, sf)
                pm = p.mean(0)
                label = "rest" if code == "T0" else (data.CLASS_NAMES[data.code_to_label(run, code)] if run in data.MI_RUNS else code)
                for j, c_ in enumerate(chan):
                    fig.add_trace(go.Scatter(x=f, y=10 * np.log10(pm[chs.index(c_)] * 1e12),
                                             name=f"{code} {data.CLASS_TR.get(label, label)}", legendgroup=code,
                                             showlegend=j == 0, line=dict(color=ui.CLASS_COLORS.get(label))), 1, j + 1)
            fig.update_xaxes(title_text="Hz", range=[1, 40])
            fig.update_yaxes(title_text="dB µV²/Hz", col=1)
            ui.plot(ui.fig_layout(fig, 380))
            st.caption(T("One [onset, onset+4 s) window per event; windows never cross a trial boundary. "
                         "Motor imagery is expected to suppress mu (8-13 Hz) and beta over C3/C4.",
                         "Her olay için [başlangıç, başlangıç+4 s) penceresi; pencereler deneme sınırını aşmaz. "
                         "Motor hayalde C3/C4'te mu (8–13 Hz) ve beta bastırması beklenir."))
    f, p = spectral.psd(X[:, i0:i1], sf)
    bp = pd.DataFrame({b: spectral.band_power(f, p, r) * 1e12 for b, r in spectral.BANDS.items()}, index=chs)
    rel = bp.div(bp.sum(axis=1), axis=0)
    fig = go.Figure(go.Heatmap(z=rel.T.values, x=chs, y=list(rel.columns), colorscale="Viridis",
                               colorbar=dict(title=T("relative", "göreli"))))
    fig.update_layout(title=T("Relative band power (selected time range)", "Göreli bant gücü (seçili zaman aralığı)"))
    ui.plot(ui.fig_layout(fig, 300))

with tab_ev:
    show = ev.copy()
    if len(show):
        show[T("class", "sınıf")] = [(T("Rest", "Dinlenme") if r.is_rest else data.CLASS_TR[data.CLASS_NAMES[r.label]])
                         if run in data.MI_RUNS else r.code for r in show.itertuples()]
    st.dataframe(show, hide_index=True)
    st.caption(T("`complete=False`: the 4 s window runs past the end of the recording and is left out.",
                  "`complete=False`: 4 s pencere kayıt sonunu aşıyor, analizden çıkarılır."))
ui.provenance(f"{data.edf_path(subject, run).name} · PhysioNet EEGMMIDB (ODC-By 1.0)")
