import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cortex import data, experiment, robot, ui

ui.hero("Motor Decoder", "Sol el · sağ el · iki el · iki ayak hareket hayali sınıflandırması (PhysioNet EEGMMIDB).",
        [ui.REAL])

runs = experiment.list_runs()
if not runs:
    st.warning("Kayıtlı deney yok. Önce embedding önbelleğini ve pilot deneyi çalıştırın:")
    st.code("python scripts/embed.py --n 10\npython scripts/run_pilot.py", language="powershell")
    st.stop()

run_name = st.selectbox("Deney", [r.name for r in runs])
R = experiment.load_run(run_name)
res, summary, folds, preds = R["result"], R["summary"], R["folds"], R["predictions"]

ov = res["pretraining_overlap"]
if ov.get("listed"):
    st.error("**Ön eğitim örtüşmesi:** EEGMMIDB (Schalk2004Bci2000) Universal Brain'in ön eğitim çalışmaları "
             "listesinde yer alıyor. Ön eğitim etiketsizdir (motor sınıfları kullanılmadı) ama kodlayıcı bu kayıtları "
             "görmüş olabilir; UB sonuçları iyimser olabilir. Ayrıntı: Research Lab → Sızıntı kontrolleri.")

c = st.columns(5)
with c[0]: ui.card("Katılımcı", str(len(res["subjects"])), ", ".join(data.subject_id(s) for s in res["subjects"][:4]) + "…")
with c[1]: ui.card("Pencere", f"{res['window_s']:.0f} s", "ipucu başlangıcından; denemeler karışmaz")
with c[2]: ui.card("Şemalar", " + ".join(res["schemes"]), f"{res['k_folds']} kat (katılımcı-bağımsız)")
with c[3]:
    n_ok = sum(c_["ok"] for c_ in res["leakage_checks"])
    ui.card("Sızıntı kontrolleri", f"{n_ok}/{len(res['leakage_checks'])}", "geçti")
with c[4]: ui.card("Süre", f"{res['duration_s'] / 60:.1f} dk", res["system"]["torch"] + (" · CUDA" if res["system"]["cuda_available"] else " · CPU"))

cc = st.columns(3)
scheme = cc[0].radio("Değerlendirme", res["schemes"],
                     format_func={"cross": "Katılımcı-bağımsız (yeni kişi)", "within": "Katılımcıya özgü (koşu bazlı)"}.get,
                     horizontal=True)
task = cc[1].radio("Görev", res["tasks"], format_func=experiment.TASK_TR.get, horizontal=True)
metric = cc[2].radio("Metrik", ["balanced_accuracy", "accuracy", "macro_f1"], horizontal=True)

sub = summary[(summary.scheme == scheme) & (summary.task == task)].copy()
f = folds[(folds.scheme == scheme) & (folds.task == task)]
chance = 1 / len(experiment.TASKS[task])

left, right = st.columns([3, 2])
with left:
    fig = go.Figure()
    for m in sub.sort_values(metric).model:
        v = f[f.model == m][metric]
        fig.add_trace(go.Box(y=v, name=m, boxpoints="all", jitter=0.4, marker_color=ui.MODEL_COLORS.get(m),
                             line_color=ui.MODEL_COLORS.get(m)))
    fig.add_hline(y=chance, line_dash="dash", line_color="#A0AEC0", annotation_text=f"şans {chance:.2f}")
    fig.update_layout(title=f"{metric} — katlar/katılımcılar üzerinde dağılım", yaxis_range=[0, 1], showlegend=False)
    ui.plot(ui.fig_layout(fig, 420))
with right:
    show = sub[["model", "balanced_accuracy", "balanced_accuracy_sd", "accuracy", "macro_f1", "p_binomial",
                "decoder_latency_ms", "n"]].sort_values("balanced_accuracy", ascending=False)
    show.columns = ["Model", "Bal. acc", "SS", "Acc", "Macro F1", "p (binom)", "Gecikme ms", "n test"]
    st.dataframe(show.style.format({"Bal. acc": "{:.3f}", "SS": "{:.3f}", "Acc": "{:.3f}", "Macro F1": "{:.3f}",
                                    "p (binom)": "{:.2g}", "Gecikme ms": "{:.2f}"}), hide_index=True)
    lat = res.get("ub_single_window_latency") or {}
    if lat:
        st.caption(f"Gecikme yalnızca sınıflandırıcıdır (1 deneme). UB modellerine ek olarak özellik çıkarımı: "
                   f"ön işlem {lat['processor_ms']:.0f} ms + encoder {lat['encoder_ms']:.0f} ms / 4 s pencere "
                   f"({lat['device'].upper()}).")

st.subheader("Karışıklık matrisleri (tüm test denemeleri birleştirilmiş)")
names = [data.CLASS_TR[data.CLASS_NAMES[k]] for k in experiment.TASKS[task]]
cols = st.columns(len(sub))
for col, m in zip(cols, sorted(sub.model)):
    row = sub[sub.model == m].iloc[0]
    cm = np.array(json.loads(row.confusion) if isinstance(row.confusion, str) else row.confusion)
    cmn = cm / cm.sum(1, keepdims=True)
    fig = go.Figure(go.Heatmap(z=cmn, x=names, y=names, colorscale="Teal", zmin=0, zmax=1, showscale=False,
                               text=[[f"{cmn[i, j]:.2f}<br>({cm[i, j]})" for j in range(len(names))] for i in range(len(names))],
                               texttemplate="%{text}"))
    fig.update_layout(title=m, xaxis_title="Tahmin", yaxis_title="Gerçek", yaxis=dict(autorange="reversed"))
    with col:
        ui.plot(ui.fig_layout(fig, 330, margin=dict(l=60, r=10, t=40, b=60)))

st.subheader("Katılımcı bazında doğruluk")
ps = R["per_subject"]
ps = ps[(ps.scheme == scheme) & (ps.task == task)]
fig = px.strip(ps.assign(katılımcı=ps.subject.map(data.subject_id)), x="katılımcı", y="accuracy", color="model",
               color_discrete_map=ui.MODEL_COLORS)
fig.add_hline(y=chance, line_dash="dash", line_color="#A0AEC0")
ui.plot(ui.fig_layout(fig, 340, yaxis_range=[0, 1]))

with st.expander("Kat ayrıntıları ve seçilen hiperparametreler"):
    st.dataframe(f[["model", "fold", "test_subjects", "balanced_accuracy", "accuracy", "macro_f1", "fit_seconds",
                    "decoder_latency_ms", "params"]], hide_index=True)

st.subheader("Tek deneme tahmini")
st.caption("Katılımcı-bağımsız katta bu kişiyi hiç görmemiş model ile kayıtlı bir denemenin gerçek tahmini.")
cc = st.columns(4)
subj = cc[0].selectbox("Katılımcı", res["subjects"], format_func=data.subject_id)
model_name = cc[1].selectbox("Model", [m for m in ("UB+LogReg", "UB+MLP") if m in res["models"]] or res["models"])
model_dir = experiment.paths.STUDIO / res["model_dir"]
try:
    model, why = robot.replay_model(subj, model_name, task if task in res["tasks"] else "4class", model_dir)
    feature = model.feature
    runs_for = data.MI_LEFT_RIGHT if task == "lr" else data.MI_HANDS_FEET if task == "hf" else data.MI_RUNS
    trials = robot.replay_trials(subj, runs_for, model, feature)
    k = cc[2].number_input("Deneme #", 0, len(trials) - 1, 0)
    row = trials.iloc[int(k)]
    probs = {data.CLASS_TR[data.CLASS_NAMES[int(c[2:])]]: row[c] for c in trials.columns if c.startswith("p_")}
    fig = go.Figure(go.Bar(x=list(probs.values()), y=list(probs.keys()), orientation="h",
                           marker_color=[ui.CLASS_COLORS[data.CLASS_NAMES[int(c[2:])]] for c in trials.columns if c.startswith("p_")]))
    fig.update_layout(xaxis_range=[0, 1], title=f"R{int(row.run):02d} @ {row.onset:.1f}s · gerçek: "
                      f"{data.CLASS_TR[data.CLASS_NAMES[int(row.label)]]}")
    ui.plot(ui.fig_layout(fig, 260))
    st.caption(f"Model: {model_name}, {why}.")
except FileNotFoundError as e:
    st.info(str(e))
