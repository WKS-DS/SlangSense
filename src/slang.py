"""The crypto slang list and the functions that find and translate slang in a post.

Notebook 02 uses find_slang to flag slang-heavy posts, and the demo app uses the same
functions, so the demo flags a post exactly as the test set was flagged.
"""

import re
from pathlib import Path

import pandas as pd

SLANG_PATH = Path(__file__).resolve().parents[1] / "data" / "slang.csv"

# term: the slang as it appears in posts (lowercase); meaning: what it means;
# plain: a short replacement that still reads well inside a sentence ("hodl" -> "hold")
SLANG = pd.read_csv(SLANG_PATH)
MEANINGS = dict(zip(SLANG["term"], SLANG["meaning"]))
PLAIN = dict(zip(SLANG["term"], SLANG["plain"]))


def term_pattern(term):
    """Regex for one slang term: its exact words, with any spacing between them."""
    return r"\s+".join(re.escape(word) for word in term.split())


SLANG_RE = re.compile(r"\b(?:" + "|".join(term_pattern(t) for t in SLANG["term"]) + r")\b")


def clean_term(match_text):
    """The slang.csv spelling of a matched term: "diamond  hands" -> "diamond hands"."""
    return " ".join(match_text.split())


def find_slang(text):
    """Slang terms found in a post, in order of appearance, without repeats."""
    found = []
    for match in SLANG_RE.findall(text):
        term = clean_term(match)
        if term not in found:
            found.append(term)
    return found


def translate_slang(text):
    """The post with each slang term replaced by its plain words from slang.csv."""
    return SLANG_RE.sub(lambda match: PLAIN[clean_term(match.group())], text)
