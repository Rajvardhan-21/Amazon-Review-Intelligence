# Amazon Review Intelligence

**Full-stack customer review analytics, sentiment classification, ABSA, statistical hypothesis testing, Big Data processing, and data governance platform.**

Built as a **Group 10 B.Sc. Data Science Mini Project** at Vidyalankar School of Information Technology (VSIT), Mumbai.

---

## 1. Project Overview

Amazon Review Intelligence transforms unstructured customer reviews into structured business insights through a FastAPI backend and React + Vite + Tailwind CSS frontend. It integrates ingestion, cleaning (PySpark with automatic Pandas fallback), statistical testing, leak-free sentiment model comparison, aspect-level sentiment analysis, information security governance, PDF reporting, and a local rule-based analytics assistant (`ReviewGPT` — zero external API keys required).

## 2. Problem Statement

E-commerce teams receive tens of thousands of reviews across star ratings and product categories, making manual triage slow and subjective. This platform consolidates preprocessing, statistical validation, sentiment modeling, anomaly detection, and executive reporting into one auditable workflow.

## 3. Objectives

- Ingest Amazon reviews via KaggleHub or custom CSV / JSON / JSONL / Parquet uploads with automatic schema mapping.
- Clean, deduplicate, mask PII (SHA-256), and compute sentiment polarity using PySpark DataFrames & MLlib (with Pandas fallback when Java/Spark is unavailable).
- Validate rating-sentiment relationships and category differences using formal hypothesis tests.
- Compare classical and deep-learning sentiment classifiers on a **strict leak-free train/test split**.
- Surface trust & safety anomalies, audit logs, and role-based governance views.

## 4. Features

| Module | Implemented Functionality |
| :--- | :--- |
| **Data Management** | KaggleHub download (`rogate16/amazon-reviews-2018-full-dataset`), custom uploads, auto schema mapping, Parquet caching, SHA-256 PII masking, raw/cleaned export |
| **Big Data Pipeline** | PySpark `RegexTokenizer` + `StopWordsRemover` pipeline with automatic Pandas fallback (`USE_PYSPARK=auto`) |
| **Sentiment & ABSA** | VADER lexicon polarity scoring and aspect-based trigger-word attribution across review clauses |
| **ML Comparison** | Leak-free stratified split before vectorization; ComplementNB + LinearSVC run by default; PyTorch BiLSTM & DistilBERT are implemented as optional flags |
| **Hypothesis Testing** | Pearson/Spearman correlation, ANOVA / Kruskal-Wallis category comparisons, sampling confidence intervals (`proportion_confint`) |
| **ISM Governance** | Vectorized anomaly/spam heuristics (regex checks for emails, phones, promotional URLs), risk matrix, RBAC role definitions, SQLite audit log |
| **ReviewGPT Assistant** | Local typo-tolerant intent router backed by cached analytics and codebase introspection (no LLM API keys needed) |
| **Executive Reports** | ReportLab PDF report generation |
| **Interactive Frontend** | 10-page React dashboard with Plotly & Recharts visualizations, command palette, raw dataset viewer, and in-app code explorer |

## 5. ML & Deep Learning Model Status (Verified Against Source Code)

All models evaluate on the **exact same stratified test subset** generated before vectorization or vocabulary construction to prevent data leakage (`backend/services/ml_pipeline.py`).

| Model | Implementation File | Algorithm Details | Default Status |
| :--- | :--- | :--- | :--- |
| **Naive Bayes** | `backend/services/ml_pipeline.py` | `ComplementNB(alpha=0.5)` + sublinear 1–3 n-gram `TfidfVectorizer` | **Enabled by default** |
| **Linear SVM** | `backend/services/ml_pipeline.py` | `LinearSVC(class_weight='balanced')` + sublinear 1–3 n-gram TF-IDF | **Enabled by default** |
| **Bidirectional LSTM** | `backend/services/lstm_model.py` | PyTorch BiLSTM (train-only vocab max 12,000, embedding 96, hidden 96, dropout 0.35, masked mean pooling, class-weighted CrossEntropyLoss, validation Macro F1 checkpointing) | **Optional** (`ENABLE_LSTM=false` by default; toggle via `.env` or API request) |
| **DistilBERT** | `backend/services/distilbert_model.py` | Hugging Face `distilbert-base-uncased` fine-tuning (`AutoModelForSequenceClassification`, dynamic padding, attention masks, GPU/CPU fallback, class-weighted loss) | **Optional** (`ENABLE_DISTILBERT=false` by default; requires `torch` & `transformers` + download) |

> **Results Note:** No model accuracy numbers are hardcoded in this repository. Metrics are computed dynamically when you ingest a dataset and run `POST /api/ml/train`, then cached locally under `.gitignore`d `backend/data/cache/ml_results.json`.

## 6. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | React 18, Vite 6, Tailwind CSS 3, Plotly.js, Recharts, Framer Motion, Lucide Icons |
| **Backend** | Python, FastAPI, Uvicorn, Pydantic |
| **Data & Big Data** | Pandas, NumPy, PyArrow, KaggleHub, PySpark *(optional runtime fallback to Pandas)* |
| **Statistics** | SciPy, Statsmodels |
| **ML & NLP** | Scikit-learn, NLTK, VADER Sentiment, PyTorch *(optional BiLSTM)*, Transformers *(optional DistilBERT)* |
| **Storage & Reporting** | Parquet, SQLite (audit logs), ReportLab (PDF) |

## 7. Architecture & Project Structure

```text
Amazon-Review-Intelligence/
├── .env.example
├── .gitignore
├── LICENSE
├── README.md
├── .github/workflows/ci.yml
├── backend/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── models.py
│   ├── requirements.txt
│   ├── routers/
│   │   ├── code.py
│   │   ├── data.py
│   │   ├── ism.py
│   │   ├── ml.py
│   │   ├── overview.py
│   │   ├── reports.py
│   │   ├── reviewgpt.py
│   │   └── stats.py
│   └── services/
│       ├── absa_engine.py
│       ├── audit_service.py
│       ├── data_loader.py
│       ├── distilbert_model.py
│       ├── ism_governance.py
│       ├── lstm_model.py
│       ├── ml_pipeline.py
│       ├── pdf_report.py
│       ├── reviewgpt_engine.py
│       ├── reviewgpt_kb.py
│       ├── spark_pipeline.py
│       └── stats_engine.py
└── frontend/
    ├── .env.example
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── postcss.config.js
    ├── tailwind.config.js
    ├── vite.config.js
    ├── public/
    │   ├── ai-assistant-logo.jpg
    │   ├── brand-logo.jpg
    │   └── source-code-logo.jpg
    └── src/
        ├── App.jsx
        ├── index.css
        ├── main.jsx
        ├── services/api.js
        ├── components/ (AiAssistantWidget, CodeExplorerModal, CommandPalette, PlotlyChart, RawDatasetModal, UIPrimitives)
        └── pages/ (BigDataPage, DatasetPage, ExplorerPage, HypothesisPage, IsmPage, ModelsPage, OverviewPage, ReportsPage, ReviewGptPage, SentimentAbsaPage)
```

## 8. Dataset Description & Preprocessing

- **Default Source:** `rogate16/amazon-reviews-2018-full-dataset` via `kagglehub` (requires Kaggle credentials if downloading programmatically), or user-supplied CSV/JSON/JSONL/Parquet files.
- **Canonical Fields:** `review_text`, `rating`, `category`, `timestamp`, `product_id`, `reviewer_id`.
- **Preprocessing Steps:** Schema auto-mapping, duplicate removal, text cleaning/HTML stripping, contraction expansion, SHA-256 PII masking, token filtering, and VADER polarity computation.
- **Data Storage Policy:** Raw/cleaned Parquet datasets, trained weights (`.pt`, `.safetensors`), and runtime caches are excluded via `.gitignore` to keep the repository lightweight and avoid redistributing third-party datasets or secrets.

## 9. Installation & Execution Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/Rajvardhan-21/Amazon-Review-Intelligence.git
cd Amazon-Review-Intelligence
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
cp frontend/.env.example frontend/.env
```
Key optional settings in `.env`:
- `USE_PYSPARK=auto` (`auto`, `true`, or `false`)
- `ENABLE_LSTM=false` (set `true` to enable optional PyTorch BiLSTM training)
- `ENABLE_DISTILBERT=false` (set `true` to enable optional DistilBERT fine-tuning)
- `DISTILBERT_MAX_SAMPLES=500`
- `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`

### 3. Run the Backend
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```
API docs: `http://localhost:8000/docs` · Health check: `http://localhost:8000/api/health`

### 4. Run the Frontend
```bash
cd frontend
npm install
npm run dev
```
Frontend app: `http://localhost:5173`

## 10. Screenshots

*Genuine application screenshots can be added under `docs/screenshots/` once captured from a live local session.*

## 11. Security Note

CORS is configured strictly through `CORS_ORIGINS` (defaulting to local Vite origins) without a wildcard override. Never commit `.env`, Kaggle keys, or raw PII datasets.

## 12. Future Improvements

- Add `pytest` unit/integration tests covering cleaning, statistical tests, and API routes with a tiny synthetic fixture.
- Add Dockerfile / `docker-compose.yml` for one-command local launch (FastAPI + React).
- Deploy a live demo frontend/API preview with a small public sample dataset.
- Record verified benchmark tables across fixed random seeds and dataset sizes.

## 13. Team & Author Information

**Group 10 — VSIT B.Sc. Data Science Mini Project**

| Team Member | Role |
| :--- | :--- |
| **Rajvardhan Lalitkumar Yadav** | Big Data Lead (PySpark & Pandas pipeline, data ingestion/architecture) |
| **Aryan Pradeep Singh** | Hypothesis Testing Lead |
| **Vaibhav Saroj Sharma** | AI/ML Lead |
| **Darshan Rajmal Jain** | ISM & Documentation Lead |

Maintained by **Rajvardhan Yadav** · [GitHub](https://github.com/Rajvardhan-21) · [LinkedIn](https://www.linkedin.com/in/rajvardhan-yadav-496926370/) · [Portfolio](https://rajvardhan-phi.vercel.app/)

## 14. License

This project is intended for educational and portfolio demonstration. Confirm shared team licensing (proposed MIT License in `LICENSE`) with all Group 10 contributors.
