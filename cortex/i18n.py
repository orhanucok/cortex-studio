"""Two-language UI (English default, Turkish optional) without a key catalogue: each
visible string is written once as ``T("English", "Türkçe")`` where it is used.

The language is the Streamlit session's choice (sidebar switch, or ``?lang=tr`` in the
URL); outside Streamlit (scripts, tests) it is ``CORTEX_LANG`` (default ``en``).
"""

from __future__ import annotations

import os

LANGS = {"en": "English", "tr": "Türkçe"}
DEFAULT = os.environ.get("CORTEX_LANG", "en") if os.environ.get("CORTEX_LANG") in LANGS else "en"


def lang() -> str:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            import streamlit as st

            return st.session_state.get("lang", DEFAULT)
    except Exception:  # noqa: BLE001  (streamlit missing or no session)
        pass
    return DEFAULT


def T(en: str, tr: str) -> str:
    """The string in the current language."""
    return tr if lang() == "tr" else en


class Bi:
    """Text kept in both languages and rendered when formatted, so a value stored in
    ``st.session_state`` follows a later language switch."""

    __slots__ = ("en", "tr")

    def __init__(self, en: str, tr: str):
        self.en, self.tr = en, tr

    def __str__(self) -> str:
        return T(self.en, self.tr)

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)

    def __repr__(self) -> str:
        return f"Bi({self.en!r}, {self.tr!r})"


class BiDict(dict):
    """A mapping whose values are (english, turkish) pairs, read in the current language."""

    def __getitem__(self, key):
        en, tr = dict.__getitem__(self, key)
        return T(en, tr)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]
