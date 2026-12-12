# Contributing

Thanks for helping. Cortex Studio is a research tool, so the bar is: **real data, honest numbers.**

## Ground rules

- **No fabricated results.** Every number shown in the app or the README must come from code in
  this repository run on real recordings. Simulations are fine but must carry the `SYNTH` badge
  (`ui.SYNTH`) and say so in the text.
- **Leakage first.** New experiments split by subject (cross-subject) or by run
  (within-subject), never by window. Put new checks in `cortex/experiment.py`.
- **Pretraining overlap.** If a dataset may be in a foundation model's pretraining corpus, say
  so next to the result.
- **Licences.** Never commit model weights, EEG files or anything else under a licence that
  forbids redistribution. `.gitignore` blocks the usual file types.

## Development

```bash
pip install -e ".[dev]"
python -m cortex doctor
python tests/test_core.py        # or: pytest tests
python -m cortex studio
```

Keep pull requests focused, describe how you tested them, and include before/after
numbers when a change affects results.

## Interface text

The UI is English by default with an optional Turkish version. Write every visible string where
it is used as `T("English", "Türkçe")` (`from cortex.i18n import T`); if you don't speak Turkish,
put the English text in both places and say so in the pull request. Keep `T()` calls inside
functions or page code, not in module-level constants, so the text follows the language switch.
Text that is stored in `st.session_state` should be language-neutral data or an `i18n.Bi` value.

## Good first issues

- Proofread the English or Turkish wording of a page in `views/`
- A dataset adapter (for example through MOABB) next to `cortex/data.py`
- A reader for another file format in `cortex/userdata.py`
