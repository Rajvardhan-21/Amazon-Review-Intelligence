"""Application configuration loaded from environment variables."""
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:
    pass


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = DATA_DIR / "models"
SPARK_SCREENSHOTS_DIR = DATA_DIR / "spark_screenshots"

for _d in (DATA_DIR, RAW_DIR, CLEANED_DIR, CACHE_DIR, MODELS_DIR, SPARK_SCREENSHOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_PARQUET_PATH = RAW_DIR / "dataset_raw.parquet"
CLEANED_PARQUET_PATH = CLEANED_DIR / "dataset_cleaned.parquet"
CLEANED_CSV_PATH = CLEANED_DIR / "dataset_cleaned.csv"
METADATA_PATH = CACHE_DIR / "dataset_metadata.json"
PIPELINE_METRICS_PATH = CACHE_DIR / "pipeline_metrics.json"
ML_RESULTS_PATH = CACHE_DIR / "ml_results.json"
AUDIT_DB_PATH = CACHE_DIR / "audit_log.sqlite"

DEFAULT_KAGGLE_DATASET = os.getenv(
    "KAGGLE_DATASET", "rogate16/amazon-reviews-2018-full-dataset"
)

USE_PYSPARK = os.getenv("USE_PYSPARK", "auto").lower()
SPARK_APP_NAME = os.getenv("SPARK_APP_NAME", "AmazonReviewIntelligence")
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "2g")

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

# Optional heavy ML models
ENABLE_LSTM = os.getenv("ENABLE_LSTM", "false").lower() == "true"
ENABLE_DISTILBERT = os.getenv("ENABLE_DISTILBERT", "false").lower() == "true"
DISTILBERT_MAX_SAMPLES = int(os.getenv("DISTILBERT_MAX_SAMPLES", "500"))
