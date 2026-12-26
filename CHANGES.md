# What changed and why

| Change | Why | Where |
|---|---|---|
| 16 to 110 FAQs, 55 topics in both languages | The bot could not answer topics it had no entry for | `data/kb_faqs.csv` |
| Reply in the user's language | A Malay question could get an English answer | `retriever.py` `_in_language` |
| Filler words removed, letter groups added, answer text searched (TF-IDF) | "macam mana" matched every how-to question | `preprocess.py`, `retriever.py` |
| Thresholds chosen automatically on the dev set | The old values were too strict and set by hand | `src/tune.py`, `data/thresholds.json` |
| Better split between "find me a program" and "explain this" | FAQ questions were getting workout programs | `_is_program_query` |
| "bodyweight" mapped to "At Home" in the test labels | The dataset has no "bodyweight" equipment, so 3 tests could never pass | `data/diagnostic_set.csv` |
| More injury phrases in English and Malay | "I twisted my knee" was not caught | `SAFETY_REGEX` |
| Gemini only on fallback | It was replacing the saved FAQ answers | `app.py` |
| App runs without a secrets file | It could crash if the file was missing | `app.py` `get_api_key` |
| New 40-question test set | The old questions had been used to find faults | `data/test_set.csv` |
