# WorkoutMate MY (`fitbuddy-tp2633`)

A bilingual (**English / Bahasa Melayu**) hybrid NLP workout program finder and exercise FAQ chatbot built for **TP2633 (Natural Language Computing)** at Universiti Kebangsaan Malaysia (UKM).

> **Disclaimer:** WorkoutMate MY provides general workout and exercise literacy only—not medical advice, injury diagnosis, rehabilitation prescriptions, or personalized diet plans.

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
```toml
GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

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

## Acknowledgements & Responsible AI
- **Dataset:** Adnane Louardi — *600K+ Fitness Exercise & Workout Program Dataset* (Kaggle)
- **Guidelines:** World Health Organization (WHO) Physical Activity Guidelines; Kementerian Kesihatan Malaysia (KKM) *Garis Panduan Aktiviti Fizikal Malaysia*
- **Pretrained Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **LLM API Fallback:** Google Gemini API (`gemini-3.5-flash-lite`) via `google-genai`
- **Frameworks:** Streamlit, scikit-learn, Pandas, NumPy, Matplotlib
- **AI Assistance:** AI coding/writing assistants were used to help debug, structure code, and refine documentation; all code, evaluation runs, and submitted text were reviewed and verified by the team.

## Group Members & Contributions
| Name | Matric No. | GitHub | Responsibilities |
|---|---|---|---|
| Muhammad Firdaus bin Suhaimi | A211437 | `@a211437` | Hybrid pipeline (`src/retriever.py`), Gemini fallback, Streamlit UI (`app.py`), GitHub setup |
| *(Add teammate 2)* | *(Matric)* | *(@username)* | *e.g., Data cleaning (`src/prepare_data.py`), `kb_faqs.csv` curation & citations* |
| *(Add teammate 3)* | *(Matric)* | *(@username)* | *e.g., `src/preprocess.py`, `dev_set.csv` & `test_set.csv` curation* |
| *(Add teammate 4)* | *(Matric)* | *(@username)* | *e.g., `src/evaluate.py`, error analysis, plots & report compilation* |
