"""Shared look and small components of the Streamlit pages."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from .i18n import T

ACCENT = "#4FD1C5"
COLORS = ["#4FD1C5", "#F6AD55", "#9F7AEA", "#F56565", "#63B3ED", "#68D391", "#ED64A6", "#A0AEC0"]
CLASS_COLORS = {"left_hand": "#63B3ED", "right_hand": "#F6AD55", "both_hands": "#9F7AEA",
                "both_feet": "#68D391", "rest": "#A0AEC0"}
MODEL_COLORS = {"CSP+LDA": "#A0AEC0", "EEGNet": "#F6AD55", "UB+LogReg": "#4FD1C5", "UB+MLP": "#9F7AEA",
                "UB+LogReg (RA)": "#63B3ED"}

_template = go.layout.Template(pio.templates["plotly_dark"])
_template.layout.update(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(18,24,38,0.6)",
    font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#C9D1E0"),
    colorway=COLORS,
    margin=dict(l=50, r=20, t=40, b=40),
    xaxis=dict(gridcolor="#1F2937", zerolinecolor="#2D3748"),
    yaxis=dict(gridcolor="#1F2937", zerolinecolor="#2D3748"),
)
pio.templates["cortex"] = _template
pio.templates.default = "cortex"

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1500px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.cx-hero {padding: 0.2rem 0 0.8rem 0; border-bottom: 1px solid #1F2937; margin-bottom: 1rem;}
.cx-hero h1 {font-size: 1.9rem; margin: 0;}
.cx-hero p {color: #8A94A6; margin: 0.2rem 0 0 0;}
.cx-card {background: #121826; border: 1px solid #1F2937; border-radius: 10px; padding: 14px 16px; height: 100%;}
.cx-card .k {color: #8A94A6; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em;}
.cx-card .v {font-size: 1.45rem; font-weight: 650; color: #E6EAF2; margin-top: 2px;}
.cx-card .s {color: #8A94A6; font-size: 0.8rem; margin-top: 2px;}
.cx-badge {display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 0.72rem;
           font-weight: 600; letter-spacing: 0.04em; margin-right: 6px;}
.cx-real {background: rgba(79,209,197,0.12); color: #4FD1C5; border: 1px solid rgba(79,209,197,0.4);}
.cx-synth {background: rgba(246,173,85,0.12); color: #F6AD55; border: 1px solid rgba(246,173,85,0.45);}
.cx-warn {background: rgba(245,101,101,0.12); color: #F56565; border: 1px solid rgba(245,101,101,0.45);}
.cx-plan {background: rgba(159,122,234,0.12); color: #B794F4; border: 1px solid rgba(159,122,234,0.45);}
.cx-ok {color: #68D391;} .cx-bad {color: #F56565;}
</style>
"""


def setup() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _text(text) -> str:
    """A plain string, or an (english, turkish) pair read in the current language."""
    return T(*text) if isinstance(text, tuple) else text


def hero(title: str, subtitle: str, badges: list[tuple] | None = None) -> None:
    html = "".join(f'<span class="cx-badge cx-{kind}">{_text(text)}</span>' for kind, text in (badges or []))
    st.markdown(f'<div class="cx-hero"><h1>{title}</h1><p>{subtitle}</p><div style="margin-top:6px">{html}</div></div>',
                unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "") -> None:
    st.markdown(f'<div class="cx-card"><div class="k">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "real") -> str:
    return f'<span class="cx-badge cx-{kind}">{text}</span>'


def tag(pair: tuple[str, str]) -> str:
    """Badge HTML from a (kind, text) pair such as REAL / SYNTH / PLANNED."""
    kind, text = pair
    return badge(_text(text), kind)


REAL = ("real", ("REAL DATA", "GERÇEK VERİ"))
SYNTH = ("synth", ("SYNTHETIC SIMULATION", "SENTETİK SİMÜLASYON"))
PLANNED = ("plan", ("PLANNED RESEARCH", "PLANLANAN ARAŞTIRMA"))


def fig_layout(fig, height=360, **kw):
    fig.update_layout(height=height, **kw)
    return fig


def plot(fig, **kw):
    """Plotly chart with the Cortex template (Streamlit's theme would override it)."""
    return st.plotly_chart(fig, theme=None, **kw)


def provenance(text: str) -> None:
    st.caption(T(f"Source: {text}", f"Kaynak: {text}"))


def dataset_ready() -> bool:
    """EEGMMIDB is usable: subject 1's first imagery run (also the channel reference)."""
    from . import paths

    return (paths.EEGMMIDB_DIR / "S001" / "S001R04.edf").is_file()


def setup_hint() -> None:
    from . import paths

    st.warning(T(
        f"**PhysioNet EEGMMIDB not found** (`{paths.EEGMMIDB_DIR}`). This page needs real data. "
        "To install it, run `python -m cortex setup` in a terminal (default: 10 subjects, ~200 MB), "
        "or point `CORTEX_EEGMMIDB` to an existing folder. "
        "The **Your EEG** page works without the dataset, with your own EDF/BDF/FIF file.",
        f"**PhysioNet EEGMMIDB bulunamadı** (`{paths.EEGMMIDB_DIR}`). Bu sayfa gerçek veri ister. "
        "Kurulum için terminalde: `python -m cortex setup` (varsayılan: 10 katılımcı, ~200 MB), "
        "ya da mevcut klasörünüzü `CORTEX_EEGMMIDB` ile gösterin. "
        "**Your EEG** sayfası kendi EDF/BDF/FIF dosyanızla veri seti olmadan da çalışır."))
