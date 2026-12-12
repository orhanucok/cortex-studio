"""Cortex Studio — NeuroAI research platform (Streamlit entry point).

    streamlit run app.py      (or RUN_STUDIO.bat)
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cortex import ui  # noqa: E402

st.set_page_config(page_title="Cortex Studio", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")
ui.setup()

V = Path(__file__).resolve().parent / "views"
pages = {
    "Genel": [
        st.Page(V / "dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    ],
    "Veri & Model": [
        st.Page(V / "your_eeg.py", title="Your EEG", icon=":material/upload_file:"),
        st.Page(V / "eeg_explorer.py", title="EEG Explorer", icon=":material/monitor_heart:"),
        st.Page(V / "brain_atlas.py", title="Brain Atlas", icon=":material/neurology:"),
        st.Page(V / "ub_lab.py", title="Universal Brain Lab", icon=":material/hub:"),
    ],
    "Kod Çözme & Kontrol": [
        st.Page(V / "motor_decoder.py", title="Motor Decoder", icon=":material/psychology:"),
        st.Page(V / "robot_sim.py", title="Robot Simulation", icon=":material/precision_manufacturing:"),
    ],
    "Araştırma": [
        st.Page(V / "neuromorphic_lab.py", title="Neuromorphic Lab", icon=":material/bolt:"),
        st.Page(V / "research_lab.py", title="Research Lab", icon=":material/science:"),
        st.Page(V / "paper_lab.py", title="Paper Lab", icon=":material/article:"),
        st.Page(V / "world_model_lab.py", title="World Model Lab", icon=":material/public:"),
    ],
}

with st.sidebar:
    st.markdown("### 🧠 Cortex Studio")
    st.caption("NeuroAI araştırma platformu · Universal Brain")

nav = st.navigation(pages)
if nav.title not in ("Dashboard", "Your EEG") and not ui.dataset_ready():
    ui.hero(nav.title, "Bu modül PhysioNet EEGMMIDB verisiyle çalışır.")
    ui.setup_hint()
else:
    nav.run()

with st.sidebar:
    st.divider()
    st.caption("Model ağırlıkları CC BY-NC 4.0 — yalnızca ticari olmayan araştırma. "
               "Klinik kullanım için değildir.")
