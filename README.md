# WorkoutMate MY (`fitbuddy-tp2633`)

A bilingual (**English / Bahasa Melayu**) hybrid NLP workout program finder and exercise FAQ chatbot built for **TP2633 (Natural Language Computing)** at Universiti Kebangsaan Malaysia (UKM).

> **Disclaimer:** WorkoutMate MY provides general workout and exercise literacy only—not medical advice, injury diagnosis, rehabilitation prescriptions, or personalized diet plans.

<<<<<<< HEAD
## Architecture (4-Layer Hybrid Pipeline)
1. **Safety Gate (EN/BM):** Regex rules catch pain, injury, medical conditions, or pregnancy queries and return a non-medical redirect before any ML/LLM call.
2. **Program Recommender:** Slot extraction (`level`, `goal`, `equipment`, `max_weeks`, `max_time`) + tiered filter relaxation over the cleaned Kaggle 600K+ Workout Program dataset with expandable **Week 1 schedules**.
3. **Bilingual FAQ Retriever (`Sentence-BERT` vs `TF-IDF`):** `paraphrase-multilingual-MiniLM-L12-v2` semantic embeddings (primary) compared against a TF-IDF cosine baseline over curated EN/BM FAQs sourced from WHO and KKM guidelines.
4. **Open-Ended Fitness Fallback (`gemini-3.5-flash-lite`):** Triggered only when local retrieval returns `fallback`, answering open-ended general fitness questions in EN/BM while refusing off-topic requests.

## Quick Setup & Run
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` locally (ignored by `.gitignore`—never commit your key):
=======
## How it works
1. **Safety gate (EN/BM):** rules catch pain, injury, medical and pregnancy messages and return a fixed non-medical reply before any model runs.
2. **Vague message check:** very short messages such as "workout" get a clarifying question.
3. **Program recommender:** extracts level, goal, equipment, weeks and minutes, filters 2,597 programs, and shows the Week 1 schedule. If it relaxes a detail, the reply says which one.
4. **Bilingual FAQ retriever:** 110 entries (55 topics in English and Malay). Choose Sentence-BERT or TF-IDF in the sidebar. High score = answer, medium = three choices, low = fallback.
5. **Fallback:** an out-of-scope message, or Gemini if an API key is set. Gemini never replaces a saved FAQ answer.

## Run the app
Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
macOS / Linux: use `source .venv/bin/activate` instead of the second line.

The first Sentence-BERT start downloads the model and needs internet. TF-IDF works offline.

**Optional Gemini key:** create `.streamlit/secrets.toml` (never commit it):
>>>>>>> a50321c (Sync updated zip, tune and evaluate Sentence-BERT vs TF-IDF)
```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

<<<<<<< HEAD
Run data prep (if regenerating from raw Kaggle CSVs in `data/raw/`):
```bash
python -m src.prepare_data
```

Launch the app:
```bash
streamlit run app.py
```

Run offline evaluation (`TF-IDF` vs `Sentence-BERT` on `data/test_set.csv`):
```bash
python -m src.evaluate
```
=======
## Tune and evaluate
```bash
python -m src.tune       # chooses thresholds on data/dev_set.csv only
python -m src.evaluate   # tests on data/test_set.csv, writes outputs/
```
Add `--modes tfidf` to either command to skip Sentence-BERT.

| File | Use |
|---|---|
| `data/dev_set.csv` (44) | choosing settings |
| `data/test_set.csv` (40) | final test |
| `data/diagnostic_set.csv` (36) | earlier test questions, for finding faults only |
| `outputs/first_run/` | results of the first run on the 40 test questions |

**Results so far (TF-IDF):** 22/40 correct on the test set (first run 18/40, original version 10/40). Two faults were fixed after the first run. Sentence-BERT still has to be tuned and evaluated on this version.

To rebuild the program data, put the raw Kaggle CSVs in `data/raw/` and run `python -m src.prepare_data`.
>>>>>>> a50321c (Sync updated zip, tune and evaluate Sentence-BERT vs TF-IDF)

## Acknowledgements & Responsible AI
- **Dataset:** Adnane Louardi — *600K+ Fitness Exercise & Workout Program Dataset* (Kaggle)
- **Guidelines:** World Health Organization (WHO) Physical Activity Guidelines; Kementerian Kesihatan Malaysia (KKM) *Garis Panduan Aktiviti Fizikal Malaysia*
- **Pretrained Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM API Fallback:** Google Gemini API (`gemini-3.5-flash-lite`) via `google-genai`
- **Frameworks:** Streamlit, scikit-learn, Pandas, NumPy, Matplotlib
<<<<<<< HEAD
- **AI Assistance:** AI coding/writing assistants were used to help debug, structure code, and refine documentation; all code, evaluation runs, and submitted text were reviewed and verified by the team.
=======
- **AI assistance:** Claude was used to revise the code, draft 94 FAQ entries, expand the development set, write the test questions, run the TF-IDF evaluation, and draft the report and slides. The team is responsible for checking and understanding all submitted work.
>>>>>>> a50321c (Sync updated zip, tune and evaluate Sentence-BERT vs TF-IDF)

## Group Members & Contributions
| Name | Matric No. | GitHub | Responsibilities |
|---|---|---|---|
| Muhammad Firdaus bin Suhaimi | A211437 | `@a211437` | Hybrid pipeline (`src/retriever.py`), Gemini fallback, Streamlit UI (`app.py`), GitHub setup |
| Manveer Singh a/l Ravinder Singh | A211153 | `@a211153-boop` | Data cleaning (`src/prepare_data.py`), `kb_faqs.csv` curation & citations |
| Muhammad Aiman Faiq bin Emran | A211494 | `@aimanfaiq` | `src/preprocess.py`, `dev_set.csv` & `test_set.csv` curation |
| Muhammad Izzaat Amir bin Mohd Zakir | A211680 | `@izzatamirzaki` | `src/evaluate.py`, error analysis, plots & report compilation |