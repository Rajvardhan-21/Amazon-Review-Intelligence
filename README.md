# Amazon Review Intelligence

Commercial-grade customer review, sentiment, ABSA, hypothesis testing, and ISM governance analytics platform built for **Group 10 Mini Project**.

## Architecture

```
amazon-review-intelligence/
├── backend/
│   ├── main.py                  # FastAPI entrypoint & Swagger docs (/docs)
│   ├── config.py                # Environment & path configuration
│   ├── models.py                # Pydantic request/response schemas
│   ├── requirements.txt
│   ├── routers/
│   │   ├── data.py              # Ingestion, cleaning, export, reviews & bigdata endpoints
│   │   ├── stats.py             # Phase 2: Correlation, ANOVA/Kruskal-Wallis, Sampling & CIs
│   │   ├── ml.py                # Phase 2: Overview, Sentiment, ABSA, 4-Model Comparison
│   │   ├── ism.py               # Phase 2: Anomaly detection, Risk Matrix, Privacy, Audit Log
│   │   └── reports.py           # Phase 2: ReportLab PDF report export
│   ├── services/
│   │   ├── data_loader.py       # KaggleHub + custom CSV/JSON/JSONL/Parquet + SHA-256 PII masking
│   │   ├── spark_pipeline.py    # PySpark DataFrame & MLlib pipeline with Pandas fallback
│   │   ├── stats_engine.py      # Phase 2: SciPy/Statsmodels hypothesis testing engine
│   │   ├── absa_engine.py       # Phase 2: Aspect-Based Sentiment Analysis
│   │   ├── ml_pipeline.py       # Phase 2: Leak-free NB, SVM, optional LSTM & DistilBERT
│   │   ├── ism_governance.py    # Phase 2: Fake review flagging, Risk Matrix, Audit Log & RBAC
│   │   └── pdf_report.py        # Phase 2: ReportLab executive PDF generator
│   └── data/                    # Runtime raw/cleaned Parquet cache & SQLite audit log
└── frontend/                    # React + Vite + Tailwind CSS dark SaaS UI (9 modules)
```

## Quick Start

### Backend
```bash
cd backend
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```
Open Swagger docs at `http://localhost:8000/docs`.

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

## Group 10 Team & Roles
- **Rajvardhan Lalitkumar Yadav** — Big Data Lead
- **Aryan Pradeep Singh** — Hypothesis Testing Lead
- **Vaibhav Saroj Sharma** — AI/ML Lead
- **Darshan Rajmal Jain** — ISM & Documentation Lead
