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


# Question and function words in both languages. They appear in almost every question,
# so they create false matches ("macam mana nak ..." matches any "how to" question).
FUNCTION_WORDS = set(
    "a an the is are am was be been do does did can could will would should may i me my you your it its "
    "we they this that these those of to in on at for from with and or if as by so what which who when "
    "where why how any some there while have has had just only really "
    "apa apakah adakah kenapa mengapa bagaimana macam mana berapa bila siapa saya awak anda kita "
    "nak yang untuk dan atau dengan pada dalam di ke dari ini itu ialah adalah boleh bolehkah patut "
    "patutkah perlu perlukah betulkah kalau jika tak tidak ada".split()
)


def normalize_basic(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-")
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_for_tfidf(text: str) -> str:
    tokens = normalize_basic(text).split()
    return " ".join(SHORTHAND_MAP.get(tok, tok) for tok in tokens)


def content_words(text: str) -> str:
    """TF-IDF input for the FAQ layer: shorthand expanded, function words removed."""
    return " ".join(t for t in expand_for_tfidf(text).split() if t not in FUNCTION_WORDS)


def prepare_for_embedding(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


MALAY_MARKERS = set(
    "apa apakah adakah kenapa mengapa bagaimana macam mana berapa bila siapa bolehkah boleh patut "
    "patutkah perlu perlukah betulkah saya awak anda nak tak tidak untuk yang dan atau dengan pada "
    "dalam semasa selepas sebelum senaman bersenam latihan otot kaki lutut bahu dada sakit rumah "
    "gim cadangkan pelan jadual rutin tahap pemula seminggu minit rehat berat badan beban ke elok "
    "nak masa buat cuaca esok masak".split()
)


def detect_language(text: str) -> str:
    """Return 'ms' when at least a quarter of the words are common Malay words, else 'en'."""
    tokens = normalize_basic(text).split()
    hits = sum(tok in MALAY_MARKERS for tok in tokens)
    return "ms" if tokens and hits / len(tokens) >= 0.25 else "en"
