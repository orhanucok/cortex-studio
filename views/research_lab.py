import itertools

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import wilcoxon

from cortex import experiment, paths, ui, worldmodel
from cortex.i18n import T

ui.hero("Research Lab", T("Model comparisons, experiment parameters, statistics, leakage audit and research tracks.",
                         "Model karşılaştırmaları, deney parametreleri, istatistikler, sızıntı denetimi ve araştırma hatları."),
        [ui.REAL])

runs = experiment.list_runs()
tab_cmp, tab_stats, tab_leak, tab_robust, tab_tracks = st.tabs(
    [T("Model comparison", "Model karşılaştırma"), T("Statistics", "İstatistik"),
     T("Leakage & validity", "Sızıntı & geçerlilik"), "BrainRobust", T("Research tracks", "Araştırma hatları")])

if runs:
    R = experiment.load_run(st.sidebar.selectbox(T("Experiment", "Deney"), [r.name for r in runs]))
    res, summary = R["result"], R["summary"]

with tab_cmp:
    if not runs:
        st.info(T("No saved experiment.", "Kayıtlı deney yok."))
    else:
        piv = summary.pivot_table(index=["scheme", "task"], columns="model", values="balanced_accuracy").round(3)
        st.markdown(T("**Balanced accuracy** (mean over folds)", "**Balanced accuracy** (kat ortalaması)"))
        st.dataframe(piv.style.highlight_max(axis=1, color="#1D4044").format("{:.3f}"))
        fig = px.bar(summary, x="task", y="balanced_accuracy", color="model", barmode="group", facet_col="scheme",
                     error_y="balanced_accuracy_sd", color_discrete_map=ui.MODEL_COLORS)
        fig.add_hline(y=0.5, line_dash="dot", line_color="#4A5568")
        fig.add_hline(y=0.25, line_dash="dot", line_color="#4A5568")
        ui.plot(ui.fig_layout(fig, 400, yaxis_range=[0, 1]))
        st.markdown(T("**Speed and cost**", "**Hız ve maliyet**"))
        f = R["folds"]
        cost = f.groupby("model").agg(**{T("train_s", "eğitim_s"): ("fit_seconds", "median"),
                                         T("latency_ms", "gecikme_ms"): ("decoder_latency_ms", "median")}).round(2)
        lat = res.get("ub_single_window_latency") or {}
        if lat:
            cost[T("features_ms (4 s window)", "özellik_ms (4 s pencere)")] = [lat["processor_ms"] + lat["encoder_ms"] if m.startswith("UB") else 0.0
                                                for m in cost.index]
        st.dataframe(cost)
        with st.expander(T("Experiment parameters (results.json)", "Deney parametreleri (results.json)")):
            st.json({k: v for k, v in res.items() if k not in ("summary", "leakage_checks")})

with tab_stats:
    if runs:
        ps = R["per_subject"]
        cc = st.columns(2)
        scheme = cc[0].radio(T("Scheme", "Şema"), res["schemes"], horizontal=True, key="st_s")
        task = cc[1].radio(T("Task", "Görev"), res["tasks"], format_func=experiment.TASK_TR.get, horizontal=True, key="st_t")
        g = ps[(ps.scheme == scheme) & (ps.task == task)].pivot(index="subject", columns="model", values="accuracy")
        rows = []
        for a, b in itertools.combinations(g.columns, 2):
            d = (g[a] - g[b]).dropna()
            p = wilcoxon(g[a], g[b]).pvalue if len(d) >= 5 and (d != 0).any() else float("nan")
            rows.append({"A": a, "B": b, T("mean_diff", "ortalama_fark"): d.mean(), T("A_wins", "A_kazanır"): int((d > 0).sum()),
                         T("B_wins", "B_kazanır"): int((d < 0).sum()), "p_wilcoxon": p, "n": len(d)})
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
        st.caption(T("Paired Wilcoxon signed-rank test on per-subject accuracy (no multiple-comparison correction). "
                     "Power is low in the n=10 pilot; treat results as preliminary.",
                     "Katılımcı başına doğruluk üzerinde eşleştirilmiş Wilcoxon işaretli sıra testi (çoklu karşılaştırma "
                     "düzeltmesi uygulanmamıştır). n=10 pilotta güç düşüktür; sonuçlar ön bulgudur."))
        fig = go.Figure()
        for m in g.columns:
            fig.add_trace(go.Box(y=g[m], name=m, boxpoints="all", marker_color=ui.MODEL_COLORS.get(m)))
        ui.plot(ui.fig_layout(fig, 360, title=T("Accuracy per subject", "Katılımcı başına doğruluk"), showlegend=False))

with tab_leak:
    if runs:
        ov = res["pretraining_overlap"]
        st.markdown(T("#### Pretraining data overlap", "#### Ön eğitim veri örtüşmesi"))
        (st.error if ov.get("listed") else st.success)(ov["detail"])
        st.markdown(T("#### Automatic leakage checks", "#### Otomatik sızıntı kontrolleri"))
        st.dataframe(pd.DataFrame(res["leakage_checks"]), hide_index=True, height=300)
        st.markdown(T('\n#### Safeguards by design\n- **Subject separation:** in the cross-subject scheme the train / validation / test people are disjoint; hyperparameters are chosen on validation people only.\n- **Run separation:** in the within-subject scheme the trials of one run are never split between train and test.\n- **Window:** [cue, cue+4 s). Trials last 4.1-4.2 s, so two different trials never share a window. T0 rest windows are kept apart from the motor classes.\n- **Scaling:** StandardScaler / CSP / EEGNet scaling is learnt from training data only (inside the pipeline).\n- **Filtering:** a non-causal filter runs on the continuous recording (signal level, unlabelled). This is standard practice and carries no label information.\n- **Universal Brain preprocessing** (robust scaling) scales each run with its own statistics (unlabelled, within the run).\n\n#### Known threats to validity\n- **EOG / gaze confound:** in EEGMMIDB participants look at a target at the edge of the screen. NeuralBench reports that a frontal EOG proxy decodes the 4 classes at 54% (chance 25%). Control without frontal channels: BrainRobust tab (`no_frontal`).\n- **Pretraining overlap:** see above. Testing UB on a dataset other than EEGMMIDB is recommended.\n- **Small sample:** the pilot has 10 subjects; confidence intervals are wide.\n', """
#### Tasarım gereği önlemler
- **Katılımcı ayrımı:** katılımcı-bağımsız şemada eğitim / doğrulama / test kişileri ayrıktır; hiperparametreler yalnızca doğrulama kişilerinde seçilir.
- **Koşu ayrımı:** katılımcıya özgü şemada bir koşunun denemeleri hiçbir zaman eğitim ve teste bölünmez.
- **Pencere:** [ipucu, ipucu+4 s) — denemeler 4,1–4,2 s sürer, iki farklı deneme aynı pencereye girmez. T0 dinlenme pencereleri motor sınıflarından ayrı tutulur.
- **Ölçekleme:** StandardScaler / CSP / EEGNet ölçeği yalnızca eğitim verisinden öğrenilir (pipeline içinde).
- **Filtreleme:** sürekli kayıt üzerinde nedensel olmayan filtre uygulanır (sinyal düzeyinde, etiketsiz) — standart uygulama; etiket bilgisi taşımaz.
- **Universal Brain ön işlemesi** (robust scaling) her koşuyu kendi istatistikleriyle ölçekler (etiketsiz, koşu içinde).

#### Bilinen geçerlilik tehditleri
- **EOG / bakış karışıklığı:** EEGMMIDB'de katılımcılar ekran kenarındaki hedefe bakar. NeuralBench, ön (frontal) EOG vekilinin 4 sınıfı %54 doğrulukla (şans %25) çözdüğünü raporlar. Ön kanallar olmadan kontrol: BrainRobust sekmesi (`no_frontal`).
- **Ön eğitim örtüşmesi:** yukarıda. UB'nin EEGMMIDB dışı bir veri setinde de test edilmesi önerilir.
- **Küçük örneklem:** pilot 10 katılımcı; güven aralıkları geniştir.
"""))

with tab_robust:
    files = sorted((paths.RESULTS / "robust").glob("brainrobust_*.csv"), reverse=True) if (paths.RESULTS / "robust").is_dir() else []
    if not files:
        st.info(T("No BrainRobust result yet. To run it:", "Henüz BrainRobust sonucu yok. Çalıştırmak için:"))
    else:
        df = pd.read_csv(st.selectbox(T("Result file", "Sonuç dosyası"), files, format_func=lambda p: p.name))
        agg = df.groupby(["channel_set", "n_channels", "model"]).balanced_accuracy.agg(["mean", "std"]).reset_index()
        curve = agg[agg.channel_set != "no_frontal"].sort_values("n_channels")
        fig = px.line(curve, x="n_channels", y="mean", color="model", error_y="std", markers=True, log_x=True,
                      color_discrete_map=ui.MODEL_COLORS)
        nf = agg[agg.channel_set == "no_frontal"]
        for _, r in nf.iterrows():
            fig.add_trace(go.Scatter(x=[r.n_channels], y=[r["mean"]], mode="markers", marker_symbol="x", marker_size=12,
                                     marker_color=ui.MODEL_COLORS.get(r.model), name=T(f"{r.model} · no frontal", f"{r.model} · ön kanalsız")))
        task = df.task.iloc[0] if "task" in df else "4class"
        chance = 0.25 if task == "4class" else 0.5
        fig.add_hline(y=chance, line_dash="dot", annotation_text=T("chance", "şans") + f" ({experiment.TASK_TR.get(task, task)})")
        fig.update_xaxes(tickvals=[4, 8, 16, 32, 64])
        ui.plot(ui.fig_layout(fig, 420, yaxis_title="balanced accuracy", xaxis_title=T("number of electrodes", "elektrot sayısı")))
        st.dataframe(agg.round(3), hide_index=True)
    st.code("python scripts/run_robust.py --n 10 --sets n4 n8 n16 n32 all no_frontal", language="powershell")

with tab_tracks:
    st.dataframe(pd.DataFrame(worldmodel.research_tracks()).rename(columns=dict(
        name=T("Track", "Hat"), goal=T("Goal", "Amaç"), status=T("Status", "Durum"),
        ready=T("Ready infrastructure", "Hazır altyapı"), next=T("Next step", "Sonraki adım"))), hide_index=True)
