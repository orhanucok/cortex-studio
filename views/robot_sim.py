import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cortex import data, experiment, robot, ui
from cortex.i18n import T

ui.hero("Robot Simulation", T("A virtual mobile robot driven by real EEG decoder predictions.",
                              "Gerçek EEG sınıflandırıcı tahminleriyle hareket eden sanal mobil robot."),
        [ui.REAL, ("synth", ("ROBOT PHYSICS SYNTHETIC", "ROBOT FİZİĞİ SENTETİK"))])

tab_replay, tab_live = st.tabs([T("Recorded EEG replay", "Kayıtlı EEG replay"), T("Live EEG control", "Canlı EEG kontrolü")])

with tab_live:
    ok, msg = robot.LiveEEGSource.available()
    st.markdown(ui.badge(T("LIVE MODE", "CANLI MOD"), "warn")
                + T(" This mode works only with a real EEG stream (LSL); replay data or synthetic signals are never used here.",
                    " Bu mod yalnızca gerçek bir EEG akışıyla (LSL) çalışır; replay verisi veya sentetik sinyal burada kullanılmaz."),
                unsafe_allow_html=True)
    if not ok:
        st.info(T(f"Live control unavailable: {msg}", f"Canlı kontrol kullanılamıyor: {msg}"))
    else:
        if st.button(T("Search for LSL EEG streams", "LSL EEG akışı ara")):
            streams = robot.LiveEEGSource().find_streams()
            st.write(T(f"{len(streams)} streams found.", f"{len(streams)} akış bulundu.") if streams
                     else T("No stream found. Is the device connected and streaming?", "Akış bulunamadı. Cihaz bağlı ve yayında mı?"))
    st.markdown(T("""
**Design of the live pipeline (to be implemented):** 64 channels from LSL (10-05 names) → 4 s sliding window →
`universal_brain` processor + encoder → the same decoder → confidence threshold → robot command.
Channel names and positions must come from the device; if its montage differs from EEGMMIDB, the decoder must be
recalibrated (cross-subject models do not transfer directly to different hardware).""", """
**Canlı hattın tasarımı (uygulanacak):** LSL'den 64 kanal (10-05 adları) → 4 s kayan pencere →
`universal_brain` processor + encoder → aynı sınıflandırıcı → güven eşiği → robot komutu.
Kanal adları/konumları cihazdan okunmalı; EEGMMIDB ile aynı montaj değilse sınıflandırıcı yeniden
kalibre edilmelidir (katılımcı-bağımsız modeller farklı donanıma doğrudan taşınamaz)."""))

with tab_replay:
    runs = experiment.list_runs()
    if not runs:
        st.warning(T("No trained decoder. Run `python scripts/run_pilot.py`.",
                     "Eğitilmiş sınıflandırıcı yok. `python scripts/run_pilot.py` çalıştırın."))
        st.stop()
    res = experiment.load_run(runs[0])["result"]
    model_dir = experiment.paths.STUDIO / res["model_dir"]

    with st.sidebar:
        st.markdown(T("#### Replay settings", "#### Replay ayarları"))
        elig = data.eligibility_table()
        options = elig[elig.eligible.astype(bool)].subject.tolist()
        subject = st.selectbox(T("Subject", "Katılımcı"), options,
                               format_func=lambda s: data.subject_id(s) + (" · pilot" if s in res["subjects"] else ""))
        model_name = st.selectbox(T("Decoder", "Sınıflandırıcı"), [m for m in res["models"] if m.startswith("UB")]
                                  + [m for m in res["models"] if not m.startswith("UB")])
        run_sel = st.multiselect(T("Runs", "Koşular"), list(data.MI_RUNS), default=list(data.MI_RUNS),
                                 format_func=lambda r: f"R{r:02d}")
        threshold = st.slider(T("Confidence threshold (STOP below)", "Güven eşiği (altında DUR)"), 0.25, 0.95, 0.35, 0.01)
        speed = st.select_slider(T("Playback interval (s)", "Oynatma aralığı (s)"), [0.25, 0.5, 1.0, 2.0], value=0.5)

    key = (subject, model_name, tuple(run_sel), res["stamp"])
    if st.session_state.get("rb_key") != key:
        try:
            with st.spinner(T("Computing predictions (embeddings extracted live if needed)…",
                              "Tahminler hesaplanıyor (gerekirse embedding canlı çıkarılır)…")):
                model, why = robot.replay_model(subject, model_name, "4class", model_dir)
                trials = robot.replay_trials(subject, run_sel, model, model.feature)
        except Exception as e:  # noqa: BLE001
            st.error(T(f"Could not prepare the replay: {e}", f"Replay hazırlanamadı: {e}"))
            st.stop()
        st.session_state.update(rb_key=key, rb_trials=trials, rb_why=why, rb_classes=model.classes_, rb_i=0,
                                rb_state=robot.RobotState(), rb_log=[], rb_play=False)

    trials = st.session_state.rb_trials
    classes = st.session_state.rb_classes
    arena = robot.Arena()
    st.caption(T(f"Model: **{model_name}**, {st.session_state.rb_why}. The robot moves only on the probabilities this "
                 "model produces from recorded EEG; the true label is shown for comparison only.",
                 f"Model: **{model_name}** — {st.session_state.rb_why}. Robot yalnızca bu modelin kayıtlı EEG'den ürettiği "
                 "olasılıklarla hareket eder; gerçek etiket yalnızca karşılaştırma için gösterilir."))

    def advance():
        i = st.session_state.rb_i
        if i >= len(trials):
            st.session_state.rb_play = False
            return
        row = trials.iloc[i]
        proba = row[[f"p_{int(c)}" for c in classes]].to_numpy(float)
        (action, label), pred, conf = robot.decide(proba, classes, threshold)
        st.session_state.rb_state = robot.step(st.session_state.rb_state, action, arena)
        intended = robot.ACTIONS[int(row.label)][0]
        # language-neutral keys; class/command names are translated when shown
        st.session_state.rb_log.append(dict(i=i, run=int(row.run), onset=float(row.onset), true=int(row.label),
                                            pred=int(pred), conf=conf, action=action,
                                            correct=action == intended, stopped=action == "STOP"))
        st.session_state.rb_i = i + 1

    def toggle_play():
        st.session_state.rb_play = not st.session_state.rb_play

    def reset():
        st.session_state.update(rb_i=0, rb_state=robot.RobotState(), rb_log=[], rb_play=False)

    def run_all():
        st.session_state.rb_play = False
        while st.session_state.rb_i < len(trials):
            advance()

    def cls_name(k: int) -> str:
        return data.CLASS_TR[data.CLASS_NAMES[int(k)]]

    def action_name(code: str) -> str:
        if code == "STOP":
            return robot.stop_action()[1]
        return next(robot.ACTIONS[k][1] for k in range(4) if robot.ACTIONS[k][0] == code)

    b = st.columns(5)
    b[0].button(T("⏸ Pause", "⏸ Duraklat") if st.session_state.rb_play else T("▶ Play", "▶ Oynat"), type="primary",
                on_click=toggle_play)
    b[1].button(T("Step ⏭", "Adım ⏭"), on_click=advance)
    b[2].button(T("Reset ↺", "Sıfırla ↺"), on_click=reset)
    b[3].button(T("Run all ⏩", "Tümünü çalıştır ⏩"), on_click=run_all)

    def draw():
        s = st.session_state.rb_state
        fig = go.Figure()
        h = arena.half
        fig.add_shape(type="rect", x0=-h, y0=-h, x1=h, y1=h, line=dict(color="#4A5568", width=2))
        tr = np.array(s.trail)
        fig.add_trace(go.Scatter(x=tr[:, 0], y=tr[:, 1], mode="lines+markers", line=dict(color="#4FD1C5", width=2),
                                 marker=dict(size=4), name=T("trail", "iz")))
        L = 0.35
        pts = [(s.x + L * math.cos(s.heading), s.y + L * math.sin(s.heading)),
               (s.x + 0.6 * L * math.cos(s.heading + 2.5), s.y + 0.6 * L * math.sin(s.heading + 2.5)),
               (s.x + 0.6 * L * math.cos(s.heading - 2.5), s.y + 0.6 * L * math.sin(s.heading - 2.5))]
        last = st.session_state.rb_log[-1] if st.session_state.rb_log else None
        color = "#F56565" if last and last["stopped"] else "#F6AD55"
        fig.add_shape(type="path", path="M " + " L ".join(f"{x:.3f},{y:.3f}" for x, y in pts) + " Z",
                      fillcolor=color, line=dict(color="#E6EAF2"))
        fig.update_layout(xaxis=dict(range=[-h - 0.3, h + 0.3], scaleanchor="y", showgrid=True, zeroline=False),
                          yaxis=dict(range=[-h - 0.3, h + 0.3], zeroline=False), showlegend=False,
                          title=T(f"Trial {st.session_state.rb_i}/{len(trials)}", f"Deneme {st.session_state.rb_i}/{len(trials)}"))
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
                ui.card(T("Last command", "Son komut"), action_name(last.action),
                        T(f"predicted: {cls_name(last.pred)} · confidence {last.conf:.2f} · true: {cls_name(last.true)}",
                          f"tahmin: {cls_name(last.pred)} · güven {last.conf:.2f} · gerçek: {cls_name(last.true)}"))
                st.write("")
                c = st.columns(3)
                moved = log[~log.stopped]
                with c[0]: ui.card(T("Correct commands", "Doğru komut"), f"{moved.correct.mean():.0%}" if len(moved) else "—",
                                   T(f"{len(moved)} moves", f"{len(moved)} hareket"))
                with c[1]: ui.card(T("Stops", "Durma"), f"{log.stopped.mean():.0%}", T(f"{int(log.stopped.sum())} times", f"{int(log.stopped.sum())} kez"))
                with c[2]: ui.card(T("Accuracy without threshold", "Eşiksiz doğruluk"), f"{(log.pred == log.true).mean():.0%}",
                                   T(f"{len(log)} trials", f"{len(log)} deneme"))
                show = log.tail(8).iloc[::-1]
                st.dataframe(pd.DataFrame({
                    "run": show.run, "onset": show.onset,
                    T("true", "gerçek"): show.true.map(cls_name), T("predicted", "tahmin"): show.pred.map(cls_name),
                    T("confidence", "güven"): show.conf.round(3), T("command", "komut"): show.action.map(action_name)}),
                    hide_index=True, height=300)
            else:
                st.info(T("Start with ▶ Play. Commands: left hand → turn left, right hand → turn right, both hands → "
                          "forward, both feet → back, confidence < threshold → STOP.",
                          "▶ Oynat ile başlatın. Komutlar: sol el → sola dön, sağ el → sağa dön, iki el → ileri, "
                          "iki ayak → geri, güven < eşik → DUR."))

    player()

    st.subheader(T("Confidence threshold analysis", "Güven eşiği analizi"))
    P = trials[[f"p_{int(c)}" for c in classes]].to_numpy(float)
    pred = classes[P.argmax(1)]
    conf = P.max(1)
    ths = np.linspace(0.25, 0.95, 57)
    cov = [(conf >= t).mean() for t in ths]
    acc = [(pred[conf >= t] == trials.label.to_numpy()[conf >= t]).mean() if (conf >= t).any() else np.nan for t in ths]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ths, y=acc, name=T("accuracy on trials that moved", "hareket edilen denemelerde doğruluk")))
    fig.add_trace(go.Scatter(x=ths, y=cov, name=T("share of trials that moved (coverage)", "hareket oranı (kapsama)")))
    fig.add_vline(x=threshold, line_dash="dash")
    fig.add_hline(y=0.25, line_dash="dot", line_color="#A0AEC0")
    ui.plot(ui.fig_layout(fig, 320, xaxis_title=T("threshold", "eşik"), yaxis_range=[0, 1]))
    st.caption(T("The selective-prediction curve comes from this subject's real predictions. A higher threshold makes "
                 "the robot move less often but more accurately.",
                 "Seçici tahmin eğrisi bu katılımcının gerçek tahminlerinden hesaplanır. Eşik yükseldikçe robot daha "
                 "seyrek ama daha isabetli hareket eder."))
