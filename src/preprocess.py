"""Text preprocessing: lexical expansion for TF-IDF vs light cleanup for SBERT."""

from __future__ import annotations

import re

SHORTHAND_MAP: dict[str, str] = {
    "wo": "workout",
    "prog": "program",
    "mins": "minutes",
    "min": "minutes",
    "wk": "week",
    "wks": "weeks",
    "db": "dumbbell",
    "dbs": "dumbbell",
    "bb": "barbell",
    "bw": "bodyweight",
    "kb": "kettlebell",
    "eq": "equipment",
    "beg": "beginner",
    "ppl": "push pull legs",
    "doms": "muscle soreness",
    "lose": "loss",
}


def normalize_basic(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-")
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_for_tfidf(text: str) -> str:
    tokens = normalize_basic(text).split()
    return " ".join(SHORTHAND_MAP.get(tok, tok) for tok in tokens)


def prepare_for_embedding(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()