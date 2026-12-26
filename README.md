# WorkoutMate MY (`fitbuddy-tp2633`)

A bilingual (**English / Bahasa Melayu**) hybrid NLP workout program finder and exercise FAQ chatbot built for **TP2633 (Natural Language Computing)** at Universiti Kebangsaan Malaysia (UKM).

> **Disclaimer:** WorkoutMate MY provides general workout and exercise literacy only—not medical advice, injury diagnosis, rehabilitation prescriptions, or personalized diet plans.

---

## How It Works

1. **Safety Gate (EN/BM):** Regex rules catch pain, injury, medical conditions, and pregnancy queries and return a fixed non-medical redirect before any model runs.
2. **Vague Message Check:** Very short messages (e.g., `"workout"`, `"senaman"`) prompt a clarifying question.
3. **Program Recommender:** Extracts `level`, `goal`, `equipment`, `max_weeks`, and `max_time`, filters **2,597** cleaned programs from the Kaggle 600K+ dataset, and displays the **Week 1 schedule**. If a filter is relaxed, the reply states which one.
4. **Bilingual FAQ Retriever:** Searches **110** curated entries (**55** topics in both English and Malay). Switch between **Sentence-BERT** (`paraphrase-multilingual-MiniLM-L12-v2`) and **TF-IDF** in the sidebar.
   - **High score:** returns the curated answer with source citation.
   - **Medium score:** offers three clickable clarification choices.
   - **Low score:** triggers fallback.
5. **Fallback (`gemini-3.5-flash-lite`):** Handles out-of-scope or open-ended fitness questions only when an API key is configured. Gemini never replaces a saved FAQ answer.

---

## Quick Start

### 1. Set Up & Run the App

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

- The first **Sentence-BERT** start downloads the pretrained model and requires internet.
- **TF-IDF** runs completely offline.

### 2. Optional Gemini API Key

Create `.streamlit/secrets.toml` locally (already ignored by `.gitignore`—never commit your key):

```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

---

## Tune, Evaluate & Rebuild Data

```bash
python -m src.tune       # Chooses confidence thresholds on data/dev_set.csv only
python -m src.evaluate   # Evaluates on data/test_set.csv and writes outputs/
```

- Add `--modes tfidf` to either command to skip Sentence-BERT.
- To rebuild the cleaned program dataset, place the raw Kaggle CSVs in `data/raw/` and run:
  ```bash
  python -m src.prepare_data
  ```

### Evaluation Datasets & Outputs

| Path | Purpose |
|---|---|
| `data/dev_set.csv` (44) | Threshold tuning and development checks |
| `data/test_set.csv` (40) | Held-out final evaluation |
| `data/diagnostic_set.csv` (36) | Earlier test questions kept for fault finding only |
| `outputs/first_run/` | Baseline results from the first run on the 40 test questions |

**Results so far (TF-IDF):** **22/40** correct on the held-out test set (first run: `18/40`; original version: `10/40`). Two faults were fixed after the first run. Sentence-BERT still needs to be tuned and evaluated on this version.

---

## Acknowledgements & Responsible AI

- **Dataset:** Adnane Louardi — *600K+ Fitness Exercise & Workout Program Dataset* (Kaggle)
- **Guidelines:** World Health Organization (WHO) Physical Activity Guidelines; Kementerian Kesihatan Malaysia (KKM) *Garis Panduan Aktiviti Fizikal Malaysia*
- **Pretrained Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM API Fallback:** Google Gemini API (`gemini-3.5-flash-lite`) via `google-genai`
- **Frameworks:** Streamlit, scikit-learn, Pandas, NumPy, Matplotlib
- **AI Assistance:** Claude was used to revise the code, draft 94 FAQ entries, expand the development set, write the test questions, run the TF-IDF evaluation, and draft the report and slides. The team is responsible for checking and understanding all submitted work.

---

## Group Members & Contributions

| Name | Matric No. | GitHub | Responsibilities |
|---|---|---|---|
| Muhammad Firdaus bin Suhaimi | A211437 | `@a211437` | Hybrid pipeline (`src/retriever.py`), Gemini fallback, Streamlit UI (`app.py`), GitHub setup |
| Manveer Singh a/l Ravinder Singh | A211153 | `@a211153-boop` | Data cleaning (`src/prepare_data.py`), `kb_faqs.csv` curation & citations |
| Muhammad Aiman Faiq bin Emran | A211494 | `@aimanfaiq` | `src/preprocess.py`, `dev_set.csv` & `test_set.csv` curation |
| Muhammad Izzaat Amir bin Mohd Zakir | A211680 | `@izzatamirzaki` | `src/evaluate.py`, error analysis, plots & report compilation |