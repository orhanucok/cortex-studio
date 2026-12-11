import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cortex import data, experiment, robot, ui

ui.hero("Robot Simulation", "Gerçek EEG sınıflandırıcı tahminleriyle hareket eden sanal mobil robot.",
        [ui.REAL, ("synth", "ROBOT FİZİĞİ SENTETİK")])

tab_replay, tab_live = st.tabs(["Kayıtlı EEG replay", "Canlı EEG kontrolü"])

with tab_live:
    ok, msg = robot.LiveEEGSource.available()
    st.markdown(ui.badge("CANLI MOD", "warn") + " Bu mod yalnızca gerçek bir EEG akışıyla (LSL) çalışır; "
                "replay verisi veya sentetik sinyal burada kullanılmaz.", unsafe_allow_html=True)
    if not ok:
        st.info(f"Canlı kontrol kullanılamıyor: {msg}")
    else:
        if st.button("LSL EEG akışı ara"):
            streams = robot.LiveEEGSource().find_streams()
            st.write(f"{len(streams)} akış bulundu." if streams else "Akış bulunamadı. Cihaz bağlı ve yayında mı?")
    st.markdown("""
**Canlı hattın tasarımı (uygulanacak):** LSL'den 64 kanal (10-05 adları) → 4 s kayan pencere →
`universal_brain` processor + encoder → aynı sınıflandırıcı → güven eşiği → robot komutu.
Kanal adları/konumları cihazdan okunmalı; EEGMMIDB ile aynı montaj değilse sınıflandırıcı yeniden
kalibre edilmelidir (katılımcı-bağımsız modeller farklı donanıma doğrudan taşınamaz).""")

with tab_replay:
    runs = experiment.list_runs()
    if not runs:
        st.warning("Eğitilmiş sınıflandırıcı yok. `python scripts/run_pilot.py` çalıştırın.")
        st.stop()
    res = experiment.load_run(runs[0])["result"]
    model_dir = experiment.paths.STUDIO / res["model_dir"]

    with st.sidebar:
        st.markdown("#### Replay ayarları")
        elig = data.eligibility_table()
        options = elig[elig.eligible].subject.tolist()
        subject = st.selectbox("Katılımcı", options, format_func=lambda s: data.subject_id(s) + (" · pilot" if s in res["subjects"] else ""))
        model_name = st.selectbox("Sınıflandırıcı", [m for m in res["models"] if m.startswith("UB")] + [m for m in res["models"] if not m.startswith("UB")])
        run_sel = st.multiselect("Koşular", list(data.MI_RUNS), default=list(data.MI_RUNS), format_func=lambda r: f"R{r:02d}")
        threshold = st.slider("Güven eşiği (altında DUR)", 0.25, 0.95, 0.35, 0.01)
        speed = st.select_slider("Oynatma aralığı (s)", [0.25, 0.5, 1.0, 2.0], value=0.5)

    key = (subject, model_name, tuple(run_sel), res["stamp"])
    if st.session_state.get("rb_key") != key:
        try:
            with st.spinner("Tahminler hesaplanıyor (gerekirse embedding canlı çıkarılır)…"):
                model, why = robot.replay_model(subject, model_name, "4class", model_dir)
                trials = robot.replay_trials(subject, run_sel, model, model.feature)
        except Exception as e:  # noqa: BLE001
            st.error(f"Replay hazırlanamadı: {e}")
            st.stop()
        st.session_state.update(rb_key=key, rb_trials=trials, rb_why=why, rb_classes=model.classes_, rb_i=0,
                                rb_state=robot.RobotState(), rb_log=[], rb_play=False)

    trials = st.session_state.rb_trials
    classes = st.session_state.rb_classes
    arena = robot.Arena()
    st.caption(f"Model: **{model_name}** — {st.session_state.rb_why}. Robot yalnızca bu modelin kayıtlı EEG'den ürettiği "
               "olasılıklarla hareket eder; gerçek etiket yalnızca karşılaştırma için gösterilir.")

    def advance():
        i = st.session_state.rb_i
        if i >= len(trials):
            st.session_state.rb_play = False
            return
        row = trials.iloc[i]
        proba = row[[f"p_{int(c)}" for c in classes]].to_numpy(float)
        (action, label_tr), pred, conf = robot.decide(proba, classes, threshold)
        st.session_state.rb_state = robot.step(st.session_state.rb_state, action, arena)
        intended = robot.ACTIONS[int(row.label)][0]
        st.session_state.rb_log.append(dict(i=i, run=int(row.run), onset=float(row.onset),
                                            gerçek=data.CLASS_TR[data.CLASS_NAMES[int(row.label)]],
                                            tahmin=data.CLASS_TR[data.CLASS_NAMES[pred]], güven=conf, komut=label_tr,
                                            doğru=action == intended, durdu=action == "STOP"))
        st.session_state.rb_i = i + 1

    def toggle_play():
        st.session_state.rb_play = not st.session_state.rb_play

    def reset():
        st.session_state.update(rb_i=0, rb_state=robot.RobotState(), rb_log=[], rb_play=False)

    def run_all():
        st.session_state.rb_play = False
        while st.session_state.rb_i < len(trials):
            advance()

    b = st.columns(5)
    b[0].button("⏸ Duraklat" if st.session_state.rb_play else "▶ Oynat", type="primary", on_click=toggle_play)
    b[1].button("Adım ⏭", on_click=advance)
    b[2].button("Sıfırla ↺", on_click=reset)
    b[3].button("Tümünü çalıştır ⏩", on_click=run_all)

    def draw():
        s = st.session_state.rb_state
        fig = go.Figure()
        h = arena.half
        fig.add_shape(type="rect", x0=-h, y0=-h, x1=h, y1=h, line=dict(color="#4A5568", width=2))
        tr = np.array(s.trail)
        fig.add_trace(go.Scatter(x=tr[:, 0], y=tr[:, 1], mode="lines+markers", line=dict(color="#4FD1C5", width=2),
                                 marker=dict(size=4), name="iz"))
        L = 0.35
        pts = [(s.x + L * math.cos(s.heading), s.y + L * math.sin(s.heading)),
               (s.x + 0.6 * L * math.cos(s.heading + 2.5), s.y + 0.6 * L * math.sin(s.heading + 2.5)),
               (s.x + 0.6 * L * math.cos(s.heading - 2.5), s.y + 0.6 * L * math.sin(s.heading - 2.5))]
        last = st.session_state.rb_log[-1] if st.session_state.rb_log else None
        color = "#F56565" if last and last["durdu"] else "#F6AD55"
        fig.add_shape(type="path", path="M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in pts) + " Z",
                      fillcolor=color, line=dict(color="#E6EAF2"))
        fig.update_layout(xaxis=dict(range=[-h - 0.3, h + 0.3], scaleanchor="y", showgrid=True, zeroline=False),
                          yaxis=dict(range=[-h - 0.3, h + 0.3], zeroline=False), showlegend=False,
                          title=f"Deneme {st.session_state.rb_i}/{len(trials)}")
        return fig

    @st.fragment(run_every=speed if st.session_state.rb_play else None)
    def player():
        if st.session_state.rb_play:
            advance()
        left, right = st.columns([3, 2])
        with left:
            ui.plot(ui.fig_layout(draw(), 560))
        with right:
            log = pd.DataFrame(st.session_state.rb_log)
            if len(log):
                last = log.iloc[-1]
                ui.card("Son komut", last.komut, f"tahmin: {last.tahmin} · güven {last.güven:.2f} · gerçek: {last.gerçek}")
                st.write("")
                c = st.columns(3)
                moved = log[~log.durdu]
                with c[0]: ui.card("Doğru komut", f"{moved.doğru.mean():.0%}" if len(moved) else "—", f"{len(moved)} hareket")
                with c[1]: ui.card("Durma", f"{log.durdu.mean():.0%}", f"{int(log.durdu.sum())} kez")
                with c[2]: ui.card("Eşiksiz doğruluk", f"{(log.tahmin == log.gerçek).mean():.0%}", f"{len(log)} deneme")
                st.dataframe(log.tail(8)[["run", "onset", "gerçek", "tahmin", "güven", "komut"]].iloc[::-1],
                             hide_index=True, height=300)
            else:
                st.info("▶ Oynat ile başlatın. Komutlar: sol el → sola dön, sağ el → sağa dön, iki el → ileri, "
                        "iki ayak → geri, güven < eşik → DUR.")

    player()

    st.subheader("Güven eşiği analizi")
    P = trials[[f"p_{int(c)}" for c in classes]].to_numpy(float)
    pred = classes[P.argmax(1)]
    conf = P.max(1)
    ths = np.linspace(0.25, 0.95, 57)
    cov = [(conf >= t).mean() for t in ths]
    acc = [(pred[conf >= t] == trials.label.to_numpy()[conf >= t]).mean() if (conf >= t).any() else np.nan for t in ths]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ths, y=acc, name="hareket edilen denemelerde doğruluk"))
    fig.add_trace(go.Scatter(x=ths, y=cov, name="hareket oranı (kapsama)"))
    fig.add_vline(x=threshold, line_dash="dash")
    fig.add_hline(y=0.25, line_dash="dot", line_color="#A0AEC0")
    ui.plot(ui.fig_layout(fig, 320, xaxis_title="eşik", yaxis_range=[0, 1]))
    st.caption("Seçici tahmin eğrisi bu katılımcının gerçek tahminlerinden hesaplanır. Eşik yükseldikçe robot daha "
               "seyrek ama daha isabetli hareket eder.")
