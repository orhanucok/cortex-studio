import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cortex import data, experiment, robot, ui, worldmodel as wm

ui.hero("World Model Lab", "NeuroJEPA, DINO-WM ve fiziksel planlama araştırmaları için modüler altyapı.",
        [ui.PLANNED, ui.SYNTH])

st.markdown("""
**Arayüzler** (`cortex/worldmodel.py`): `WorldModel.encode / predict`, `Planner.plan`, `Environment.reset / step`.
Gelecekteki NeuroJEPA kodlayıcısı, DINO-WM görsel özellikleri veya nöromorfik (MicroCortex) dinamik modeli bu
protokolleri uygulayarak aşağıdaki planlama hattına doğrudan takılır.
""")

st.subheader("Referans hat: öğrenilmiş dinamik + CEM planlama")
st.markdown(ui.tag(ui.SYNTH) + " Ortam (2B nokta kütle) ve fizik sentetiktir. Hedef, isteğe bağlı olarak "
            + ui.badge("GERÇEK EEG", "real") + " tahmininden gelir.", unsafe_allow_html=True)

cc = st.columns(4)
episodes = cc[0].slider("Rastgele rollout", 5, 100, 40, 5)
horizon = cc[1].slider("Planlama ufku", 3, 30, 12)
samples = cc[2].select_slider("CEM örnek", [64, 128, 256, 512], value=256)
goal_src = cc[3].radio("Hedef", ["Elle", "EEG tahmini"])

env = wm.PointMass2D()
S, A, S2 = wm.collect_rollouts(env, episodes)
model = wm.LinearDynamics().fit(S, A, S2)

if goal_src == "Elle":
    g = st.columns(2)
    goal = np.array([g[0].slider("hedef x", -1.8, 1.8, 1.2), g[1].slider("hedef y", -1.8, 1.8, 1.0)])
    why = "elle seçildi"
else:
    runs = experiment.list_runs()
    if not runs:
        st.info("EEG hedefi için önce pilot deneyi çalıştırın.")
        st.stop()
    res = experiment.load_run(runs[0])["result"]
    g = st.columns(3)
    subject = g[0].selectbox("Katılımcı", res["subjects"], format_func=data.subject_id)
    try:
        clf, src = robot.replay_model(subject, "UB+LogReg", "4class", experiment.paths.STUDIO / res["model_dir"])
    except FileNotFoundError as e:
        st.info(str(e))
        st.stop()
    trials = robot.replay_trials(subject, data.MI_RUNS, clf)
    k = g[1].number_input("Deneme", 0, len(trials) - 1, 0)
    row = trials.iloc[int(k)]
    probs = row[[f"p_{int(c)}" for c in clf.classes_]].to_numpy(float)
    pred = int(clf.classes_[probs.argmax()])
    goal = wm.goal_from_decoder(pred)
    why = (f"{data.subject_id(subject)} R{int(row.run):02d}: tahmin **{data.CLASS_TR[data.CLASS_NAMES[pred]]}** "
           f"(güven {probs.max():.2f}; gerçek {data.CLASS_TR[data.CLASS_NAMES[int(row.label)]]}) → hedef {goal}")
    g[2].markdown(why)

planner = wm.CEMPlanner(horizon=horizon, samples=samples)
traj = wm.run_mpc(wm.PointMass2D(), model, planner, goal, steps=50, seed=3)

c = st.columns(4)
with c[0]: ui.card("Dinamik R²", f"{model.r2:.4f}", f"{len(S)} geçiş üzerinde")
with c[1]: ui.card("Son mesafe", f"{np.linalg.norm(traj[-1, :2] - goal):.3f}", "hedefe")
with c[2]: ui.card("Planlayıcı", "CEM-MPC", f"ufuk {horizon} · {samples} örnek")
with c[3]: ui.card("Hedef kaynağı", goal_src)

fig = go.Figure()
fig.add_trace(go.Scatter(x=S[:600, 0], y=S[:600, 1], mode="markers", marker=dict(size=2, color="#4A5568"),
                         name="eğitim rollout'ları"))
fig.add_trace(go.Scatter(x=traj[:, 0], y=traj[:, 1], mode="lines+markers", marker=dict(size=4), line=dict(color="#4FD1C5"),
                         name="MPC yörüngesi"))
for k_, gl in wm.GOALS.items():
    fig.add_trace(go.Scatter(x=[gl[0]], y=[gl[1]], mode="markers+text", text=[data.CLASS_TR[data.CLASS_NAMES[k_]]],
                             textposition="top center", marker=dict(size=10, symbol="circle-open", color="#A0AEC0"),
                             showlegend=False))
fig.add_trace(go.Scatter(x=[goal[0]], y=[goal[1]], mode="markers", marker=dict(size=16, symbol="star", color="#F6AD55"),
                         name="hedef"))
fig.update_layout(xaxis=dict(range=[-2.1, 2.1], scaleanchor="y"), yaxis=dict(range=[-2.1, 2.1]))
ui.plot(ui.fig_layout(fig, 520))

st.subheader("Araştırma hatları")
st.dataframe(pd.DataFrame(wm.RESEARCH_TRACKS).rename(columns=dict(name="Hat", goal="Amaç", status="Durum",
             ready="Hazır altyapı", next="Sonraki adım")), hide_index=True)
st.caption("NeuroJEPA / DINO-WM için gereken önceden eğitilmiş görsel modeller ve ErrP veri setleri bu sürümde "
           "indirilmedi (gereksiz büyük indirme yasağı). Arayüzler bunları beklemektedir.")
