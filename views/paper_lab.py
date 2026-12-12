import json

import matplotlib.pyplot as plt
import streamlit as st

from cortex import experiment, paper, paths, ui
from cortex.i18n import T

ui.hero("Paper Lab", T("Publication-quality figures and tables: SVG · PDF · PNG · CSV · JSON · LaTeX.",
                      "Yayın kalitesinde şekiller ve tablolar: SVG · PDF · PNG · CSV · JSON · LaTeX."), [ui.REAL])

runs = experiment.list_runs()
if not runs:
    st.info(T("No saved experiment.", "Kayıtlı deney yok."))
    st.stop()
R = experiment.load_run(st.selectbox(T("Experiment", "Deney"), [r.name for r in runs]))
res = R["result"]
stem = R["dir"].name

cc = st.columns(3)
scheme = cc[0].radio(T("Scheme", "Şema"), res["schemes"], horizontal=True)
task = cc[1].radio(T("Task (confusion / per subject)", "Görev (karışıklık / katılımcı)"), res["tasks"],
                   format_func=experiment.TASK_TR.get, horizontal=True)
metric = cc[2].radio(T("Metric", "Metrik"), ["balanced_accuracy", "accuracy", "macro_f1"], horizontal=True)

figures = {
    "fig_model_comparison": paper.model_comparison(R["folds"], scheme, metric),
    "fig_confusion": paper.confusion_grid(R["predictions"], scheme, task),
    "fig_per_subject": paper.per_subject(R["per_subject"], scheme, task),
}
for name, fig in figures.items():
    st.markdown(f"**{name}**")
    svg = paper.to_bytes(fig, "svg")
    st.image(paper.to_bytes(fig, "png"), width=720)
    c = st.columns(4)
    c[0].download_button("SVG", svg, f"{stem}_{name}_{scheme}.svg", "image/svg+xml", key=name + "svg")
    c[1].download_button("PDF", paper.to_bytes(fig, "pdf"), f"{stem}_{name}_{scheme}.pdf", "application/pdf", key=name + "pdf")
    c[2].download_button("PNG (300 dpi)", paper.to_bytes(fig, "png"), f"{stem}_{name}_{scheme}.png", "image/png", key=name + "png")
    if c[3].button(T("Save to results/figures", "results/figures'a kaydet"), key=name + "save"):
        paths.FIGURES.mkdir(parents=True, exist_ok=True)
        for fmt in ("svg", "pdf", "png"):
            (paths.FIGURES / f"{stem}_{name}_{scheme}.{fmt}").write_bytes(paper.to_bytes(fig, fmt))
        st.success(T("Saved: ", "Kaydedildi: ") + f"results/figures/{stem}_{name}_{scheme}.*")
    plt.close(fig)

st.subheader(T("Tables", "Tablolar"))
tex = paper.latex_table(R["summary"], scheme, label=f"tab:mi_{scheme}")
st.code(tex, language="latex")
c = st.columns(5)
c[0].download_button("LaTeX", tex, f"{stem}_table_{scheme}.tex", "text/plain")
c[1].download_button("summary.csv", R["summary"].to_csv(index=False), f"{stem}_summary.csv", "text/csv")
c[2].download_button("folds.csv", R["folds"].to_csv(index=False), f"{stem}_folds.csv", "text/csv")
c[3].download_button("predictions.csv", R["predictions"].to_csv(index=False), f"{stem}_predictions.csv", "text/csv")
c[4].download_button("results.json", paper.results_json(R), f"{stem}_results.json", "application/json")
st.caption(T("The table reports the cross-subject and within-subject schemes separately. A paper must state the "
             "pretraining overlap (EEGMMIDB ∈ Universal Brain pretraining corpus) and the EOG control.",
             "Tablo, katılımcı-bağımsız ve katılımcıya özgü şemaları ayrı raporlar. Makalede ön eğitim örtüşmesi "
             "(EEGMMIDB ∈ Universal Brain ön eğitim korpusu) ve EOG kontrolü mutlaka belirtilmelidir."))
