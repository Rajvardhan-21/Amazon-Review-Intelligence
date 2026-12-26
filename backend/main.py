"""FastAPI entrypoint for Amazon Review Intelligence."""
from __future__ import annotations

import platform
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import CLEANED_PARQUET_PATH, CORS_ORIGINS, RAW_PARQUET_PATH
from backend.models import HealthResponse
from backend.routers import code as code_router
from backend.routers import data as data_router
from backend.routers import ism as ism_router
from backend.routers import ml as ml_router
from backend.routers import overview as overview_router
from backend.routers import reports as reports_router
from backend.routers import reviewgpt as reviewgpt_router
from backend.routers import stats as stats_router
from backend.services.audit_service import init_audit_db
from backend.services.spark_pipeline import detect_spark_runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_audit_db()
    yield


app = FastAPI(
    title="Amazon Review Intelligence API",
    description=(
        "Commercial-grade customer review, sentiment, ABSA, statistical hypothesis testing, "
        "Big Data (PySpark), and ISM governance analytics platform — Group 10 Mini Project."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS + ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data_router.router)
app.include_router(overview_router.router)
app.include_router(stats_router.router)
app.include_router(ml_router.router)
app.include_router(ism_router.router)
app.include_router(reports_router.router)
app.include_router(reviewgpt_router.router)
app.include_router(code_router.router)


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    runtime = detect_spark_runtime()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        dataset_loaded=RAW_PARQUET_PATH.exists(),
        cleaned_ready=CLEANED_PARQUET_PATH.exists(),
        pyspark_available=runtime["pyspark_available"],
        java_available=runtime["java_available"],
        python_version=platform.python_version(),
        details={
            "bigdata_engine": (
                "pyspark"
                if runtime["pyspark_available"] and runtime["java_available"]
                else "pandas_fallback"
            ),
            "swagger_docs": "/docs",
        },
    )


@app.get("/", tags=["System"])
def root():
    return {
        "name": "Amazon Review Intelligence API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }
