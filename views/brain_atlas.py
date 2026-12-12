import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from cortex import data, spectral, ui
from cortex.i18n import T

ui.hero("Brain Atlas", T("Standard 10-05 electrode positions, 2D scalp topography and a 3D view.",
                        "Standart 10-05 elektrot konumları, 2B skalp topografisi ve 3B görünüm."), [ui.REAL])

pos = data.channel_positions()


@st.cache_data(show_spinner=False)
def _elig():
    return data.eligibility_table()


@st.cache_data(max_entries=8, show_spinner=T("Loading windows…", "Pencereler yükleniyor…"))
def class_band_power(subject, band):
    X, meta = data.cached_epochs(subject, "broad")
    f, p = spectral.psd(X, data.SFREQ)
    bp = spectral.band_power(f, p, spectral.BANDS[band])  # (trials, channels)
    return bp, meta


def head_shapes(r):
    th = np.linspace(0, 2 * np.pi, 200)
    shapes = [dict(type="path", path="M " + " L ".join(f"{r * np.cos(a):.4f},{r * np.sin(a):.4f}" for a in th) + " Z",
                   line=dict(color="#4A5568", width=2))]
    shapes.append(dict(type="path", path=f"M {-0.12 * r},{0.99 * r} L 0,{1.13 * r} L {0.12 * r},{0.99 * r}",
                       line=dict(color="#4A5568", width=2)))
    return shapes


def topo(values, title, colorscale="RdBu_r", symmetric=True, unit=""):
    gx, gy, gz, r = spectral.interpolate_scalp(pos.tx, pos.ty, values)
    lim = float(np.nanmax(np.abs(gz))) if symmetric else None
    fig = go.Figure(go.Contour(x=gx, y=gy, z=gz, colorscale=colorscale, ncontours=24, line_width=0,
                               zmid=0 if symmetric else None, zmin=-lim if symmetric else None,
                               zmax=lim if symmetric else None, colorbar=dict(title=unit, thickness=12)))
    fig.add_trace(go.Scatter(x=pos.tx, y=pos.ty, mode="markers", marker=dict(size=5, color="#E6EAF2"),
                             text=[f"{c}: {v:.2f}" for c, v in zip(pos.ch, values)], hoverinfo="text"))
    fig.update_layout(title=title, shapes=head_shapes(r), showlegend=False,
                      xaxis=dict(visible=False, scaleanchor="y", range=[-1.2 * r, 1.2 * r]),
                      yaxis=dict(visible=False, range=[-1.15 * r, 1.2 * r]))
    return fig


tab_map, tab_topo, tab_3d = st.tabs([T("Electrode map", "Elektrot haritası"), T("2D topography (ERD/ERS)", "2B topografi (ERD/ERS)"),
                                     T("3D view", "3B görünüm")])

with tab_map:
    groups = {"Fp/AF": "#F56565", "F": "#F6AD55", "FC/FT": "#ECC94B", "C/T": "#4FD1C5", "CP/TP": "#63B3ED",
              "P": "#9F7AEA", "PO/O/I": "#ED64A6"}

    def region(c):
        for k, pre in (("Fp/AF", ("Fp", "AF")), ("FC/FT", ("FC", "FT")), ("CP/TP", ("CP", "TP")),
                       ("PO/O/I", ("PO", "O", "I")), ("F", ("F",)), ("C/T", ("C", "T")), ("P", ("P",))):
            if c.startswith(pre):
                return k
        return "C/T"

    reg = pos.ch.map(region)
    r = float(np.max(np.hypot(pos.tx, pos.ty)) * 1.08)
    fig = go.Figure()
    for g, col in groups.items():
        m = reg == g
        fig.add_trace(go.Scatter(x=pos.tx[m], y=pos.ty[m], mode="markers+text", text=pos.ch[m], name=g,
                                 textposition="top center", textfont=dict(size=9),
                                 marker=dict(size=13, color=col, line=dict(color="#0B0F17", width=1))))
    fig.update_layout(shapes=head_shapes(r), xaxis=dict(visible=False, scaleanchor="y"), yaxis=dict(visible=False),
                      legend=dict(orientation="h"))
    ui.plot(ui.fig_layout(fig, 620))
    st.dataframe(pos.assign(**{T("region", "bölge"): reg}).round(4), hide_index=True, height=240)
    st.caption(T("Positions from MNE's `standard_1005` montage (head frame, metres). Universal Brain maps them "
                 "to MNI305 space and uses them as channel identity.",
                 "Konumlar MNE `standard_1005` montajından (baş koordinatı, metre). Universal Brain bu konumları "
                 "MNI305 uzayına dönüştürerek kanal kimliği olarak kullanır."))

with tab_topo:
    elig = _elig()
    cc = st.columns(3)
    subject = cc[0].selectbox(T("Subject", "Katılımcı"), elig[elig.eligible.astype(bool)].subject.tolist(), format_func=data.subject_id)
    band = cc[1].selectbox(T("Band", "Bant"), list(spectral.BANDS), index=2)
    mode = cc[2].radio(T("Display", "Gösterim"), ["erd", "abs"],
                       format_func=lambda k: T("ERD/ERS (task vs rest, %)", "ERD/ERS (görev vs dinlenme, %)") if k == "erd"
                       else T("Absolute power (dB)", "Mutlak güç (dB)"))
    bp, meta = class_band_power(subject, band)
    rest = bp[meta.is_rest.astype(bool).to_numpy()].mean(0)
    erd = mode == "erd"
    vals = []
    for k in range(4):
        task = bp[(meta.label.astype(int) == k).to_numpy()].mean(0)
        vals.append(100 * (task - rest) / rest if erd else 10 * np.log10(task * 1e12))
    vals = np.array(vals)
    lim = float(np.abs(vals).max()) if erd else None
    fig = make_subplots(rows=1, cols=4, subplot_titles=[data.CLASS_TR[c] for c in data.CLASS_NAMES],
                        horizontal_spacing=0.02)
    for k in range(4):
        gx, gy, gz, r = spectral.interpolate_scalp(pos.tx, pos.ty, vals[k])
        fig.add_trace(go.Contour(x=gx, y=gy, z=gz, coloraxis="coloraxis", ncontours=24, line_width=0,
                                 hoverinfo="skip"), 1, k + 1)
        fig.add_trace(go.Scatter(x=pos.tx, y=pos.ty, mode="markers", marker=dict(size=3, color="#E6EAF2"),
                                 text=[f"{c}: {v:.1f}" for c, v in zip(pos.ch, vals[k])], hoverinfo="text"), 1, k + 1)
        ax = "" if k == 0 else str(k + 1)
        for shp in head_shapes(r):
            fig.add_shape(**shp, xref=f"x{ax}", yref=f"y{ax}")
        fig.update_xaxes(visible=False, range=[-1.15 * r, 1.15 * r], scaleanchor=f"y{ax}", row=1, col=k + 1)
        fig.update_yaxes(visible=False, range=[-1.1 * r, 1.2 * r], row=1, col=k + 1)
    fig.update_layout(coloraxis=dict(colorscale="RdBu_r" if erd else "Viridis", cmid=0 if erd else None,
                                     cmin=-lim if erd else None, cmax=lim if erd else None,
                                     colorbar=dict(title="%" if erd else "dB", thickness=12)),
                      showlegend=False)
    ui.plot(ui.fig_layout(fig, 400, margin=dict(l=5, r=5, t=40, b=5)))
    st.caption(T(f"{data.subject_id(subject)} · all 4 s windows of the six imagery runs · {band} band. "
                 "ERD (negative, blue) is the expected motor-cortex activation: right hemisphere (C4) for the left "
                 "hand, left hemisphere (C3) for the right hand. The rest reference is the T0 windows of the same runs.",
                 f"{data.subject_id(subject)} · altı hayal koşusundaki tüm 4 s pencereler · {band} bandı. "
                 "ERD (negatif, mavi) beklenen motor korteks aktivasyonudur: sol el hayalinde sağ hemisfer (C4), "
                 "sağ elde sol hemisfer (C3). Dinlenme referansı aynı koşulardaki T0 pencereleridir."))

with tab_3d:
    metric = st.radio(T("Colour", "Renk"), ["region", "erd"], horizontal=True,
                      format_func=lambda k: T("Region", "Bölge") if k == "region"
                      else T("Selected subject's ERD (right hand, %)", "Seçili katılımcının ERD'si (sağ el, %)"))
    if metric == "region":
        color = [list(groups).index(g) for g in pos.ch.map(region)]
        cs, cb = "Turbo", None
    else:
        bp, meta = class_band_power(subject, band)
        rest = bp[meta.is_rest.astype(bool).to_numpy()].mean(0)
        task = bp[(meta.label.astype(int) == 1).to_numpy()].mean(0)
        color, cs, cb = 100 * (task - rest) / rest, "RdBu_r", dict(title="%")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi / 1.7:20j]
    cx, cy, cz = pos.x.mean(), pos.y.mean(), pos.z.min() - 0.01
    rx = (pos.x.max() - pos.x.min()) / 2 * 1.02
    ry = (pos.y.max() - pos.y.min()) / 2 * 1.02
    rz = (pos.z.max() - cz) * 1.0
    fig = go.Figure(go.Surface(x=cx + rx * np.cos(u) * np.sin(v), y=cy + ry * np.sin(u) * np.sin(v),
                               z=cz + rz * np.cos(v), opacity=0.18, showscale=False,
                               colorscale=[[0, "#2D3748"], [1, "#4A5568"]], hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=pos.x, y=pos.y, z=pos.z, mode="markers+text", text=pos.ch,
                               textfont=dict(size=9, color="#E6EAF2"),
                               marker=dict(size=6, color=color, colorscale=cs, colorbar=cb,
                                           cmid=0 if cb else None)))
    fig.update_layout(scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
                                 aspectmode="data", bgcolor="rgba(0,0,0,0)"), showlegend=False)
    ui.plot(ui.fig_layout(fig, 640))
    st.caption(T("Electrodes are real montage coordinates; the head surface is a schematic ellipsoid drawn only "
                 "for orientation (not an anatomical MRI).",
                 "Elektrotlar gerçek montaj koordinatlarıdır; kafa yüzeyi yalnızca yön göstermek için çizilmiş "
                 "şematik bir elipsoittir (anatomik MR değildir)."))
