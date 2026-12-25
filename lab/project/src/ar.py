"""Arabic data by its Latin name, so that no Arabic letter has to be typed in the code.

    from ar import ar
    ar("qamar")      # the Arabic word for "moon", as the book writes it in Latin letters

The model in this book learns from Arabic and English text. The Arabic words and sentences
its experiments use are kept in ar.json, next to this file, under the names the book uses.
"""
import json
from pathlib import Path

_TEXTS = json.loads(Path(__file__).with_name("ar.json").read_text(encoding="utf-8"))


def ar(name):
    """The Arabic text kept under this name."""
    return _TEXTS[name]
