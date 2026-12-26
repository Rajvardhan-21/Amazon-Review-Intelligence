# 🚀 Amazon Review Intelligence

### AI-Powered Customer Review Analytics, Sentiment Analysis & Governance Platform

An advanced, commercial-grade analytics platform designed to transform large-scale Amazon customer reviews into meaningful business insights using **Big Data Processing, Machine Learning, Aspect-Based Sentiment Analysis (ABSA), Statistical Testing, and Information Security Management (ISM).**

🎓 Developed as a **Group 10 Mini Project**.

---

## 🌐 Project Links

| Component   | Local URL                                      |
| ----------- | ---------------------------------------------- |
| 💻 Frontend | [http://localhost:5173](http://localhost:5173) |
| ⚙️ Backend  | [http://localhost:8000/docs](http://localhost:8000/docs) |

---

## ✨ Key Features

### 📊 1. Data Management & Processing
- Amazon Reviews dataset integration using KaggleHub.
- Custom CSV, JSON, JSONL and Parquet file uploads.
- Data cleaning and preprocessing.
- SHA-256-based PII masking.
- Data export and management.

### 🤖 2. Artificial Intelligence & Machine Learning
- Customer sentiment classification.
- Aspect-Based Sentiment Analysis (ABSA).
- Naive Bayes and SVM models.
- Optional LSTM and DistilBERT integration.
- Four-model performance comparison.
- Interactive sentiment analytics.

### 📈 3. Statistical Analysis & Hypothesis Testing
- Correlation analysis.
- ANOVA and Kruskal-Wallis testing.
- Statistical sampling.
- Confidence intervals.
- Data-driven hypothesis evaluation.

### 🛡️ 4. ISM & Data Governance
- Fake review and anomaly detection.
- Risk assessment matrix.
- Privacy protection.
- Audit logging.
- Role-Based Access Control (RBAC).

### 📑 5. Automated Reporting
- Executive PDF report generation.
- Statistical analysis reports.
- Business insights and analytics.
- ReportLab-powered PDF exports.

### ⚡ 6. Big Data Processing
- PySpark DataFrame processing.
- Spark MLlib pipeline.
- Pandas fallback for environments without Spark.

---

## 🏗️ Project Architecture

```text
amazon-review-intelligence/
│
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── models.py
│   ├── requirements.txt
│   │
│   ├── routers/
│   │   ├── data.py
│   │   ├── stats.py
│   │   ├── ml.py
│   │   ├── ism.py
│   │   └── reports.py
│   │
│   ├── services/
│   │   ├── data_loader.py
│   │   ├── spark_pipeline.py
│   │   ├── stats_engine.py
│   │   ├── absa_engine.py
│   │   ├── ml_pipeline.py
│   │   ├── ism_governance.py
│   │   └── pdf_report.py
│   │
│   └── data/
│
└── frontend/
    └── React + Vite + Tailwind CSS
```

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React.js, Vite, Tailwind CSS |
| Backend | Python, FastAPI |
| Data Processing | Pandas, PySpark |
| Machine Learning | Scikit-learn, PyTorch |
| NLP & Transformers | LSTM, DistilBERT |
| Statistical Analysis | SciPy, Statsmodels |
| Database | SQLite |
| Data Handling | CSV, JSON, JSONL, Parquet |
| Visualization | Interactive Dashboards |
| Reporting | ReportLab |
| Dataset Management | KaggleHub |

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd amazon-review-intelligence
```

### 2️⃣ Backend Setup

```bash
cd backend

python -m pip install -r requirements.txt

uvicorn main:app --reload --port 8000
```

📖 Backend API Documentation:

http://localhost:8000/docs

### 3️⃣ Frontend Setup

Open another terminal:

```bash
cd frontend

npm install

npm run dev
```

🌐 Frontend Application:

http://localhost:5173

---

## 👨‍💻 Group 10 – Project Team

| Team Member | Responsibility |
|---|---|
| **Rajvardhan Lalitkumar Yadav** | Big Data Lead |
| **Aryan Pradeep Singh** | Hypothesis Testing Lead |
| **Vaibhav Saroj Sharma** | AI/ML Lead |
| **Darshan Rajmal Jain** | ISM & Documentation Lead |

---

## 🎯 Project Objective

The primary objective of Amazon Review Intelligence is to develop an integrated analytics platform that converts unstructured customer reviews into actionable insights.

By combining Big Data technologies, Machine Learning, NLP, statistical testing, and governance mechanisms, the platform aims to help understand customer opinions, identify product-related issues, evaluate sentiment patterns, and support data-driven decision-making.

---

## 👨‍💻 Developed By

**Rajvardhan Lalitkumar Yadav**  
B.Sc. Data Science Student  
Vidyalankar School of Information Technology (VSIT), Mumbai.

🔗 GitHub: https://github.com/Rajvardhan-21

---

⭐ If you find this project interesting, consider giving this repository a star!

**Built with ❤️ by Group 10 | Amazon Review Intelligence**
