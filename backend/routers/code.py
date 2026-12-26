"""Safe project source-code browser and ZIP archive export endpoints."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from backend.config import PROJECT_ROOT
from backend.services.audit_service import log_event

router = APIRouter(prefix="/api/code", tags=["Source Code"])

EXCLUDE_DIRS = {
    "node_modules",
    ".venv",
    "dist",
    "__pycache__",
    ".git",
    ".pytest_cache",
    "data",
}
EXCLUDE_FILES = {".env", "package-lock.json"}
TEXT_EXTENSIONS = {
    ".py", ".jsx", ".js", ".ts", ".tsx", ".css", ".html", ".json", ".md", ".txt", ".example", ".yml", ".yaml", ".toml",
}
BINARY_INCLUDE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".svg"}

LANG_MAP = {
    ".py": "python",
    ".jsx": "javascript",
    ".js": "javascript",
    ".css": "css",
    ".html": "html",
    ".json": "json",
    ".md": "markdown",
    ".txt": "text",
    ".example": "env",
}


def _iter_project_files(include_binary_assets: bool = False) -> List[Path]:
    files: List[Path] = []
    allowed_base = TEXT_EXTENSIONS | (BINARY_INCLUDE_EXTS if include_binary_assets else set())
    for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT):
        # Prune heavy excluded directories in-place so we never traverse node_modules or .venv
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        dp = Path(dirpath)
        for fname in sorted(filenames):
            if fname in EXCLUDE_FILES:
                continue
            if fname.startswith(".env") and fname != ".env.example":
                continue
            fpath = dp / fname
            if fpath.suffix.lower() in allowed_base or fname == ".env.example":
                files.append(fpath)
    return files


@router.get("/files")
def api_list_code_files() -> Dict[str, Any]:
    entries: List[Dict[str, Any]] = []
    total_lines = 0
    total_bytes = 0
    for path in _iter_project_files(include_binary_assets=False):
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            lines = len(text.splitlines())
        except Exception:
            lines = 0
        size = int(path.stat().st_size)
        total_lines += lines
        total_bytes += size
        ext = ".example" if path.name == ".env.example" else path.suffix.lower()
        entries.append(
            {
                "path": rel,
                "name": path.name,
                "folder": rel.split("/")[0] if "/" in rel else "root",
                "lines": lines,
                "bytes": size,
                "language": LANG_MAP.get(ext, "text"),
            }
        )
    return {
        "project_name": "amazon-review-intelligence",
        "total_files": len(entries),
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "files": entries,
    }


@router.get("/file")
def api_read_code_file(path: str = Query(..., min_length=1)) -> Dict[str, Any]:
    normalized = path.replace("\\", "/").lstrip("/")
    target = (PROJECT_ROOT / normalized).resolve()
    root = PROJECT_ROOT.resolve()

    if not target.is_relative_to(root):
        raise HTTPException(status_code=400, detail="Invalid file path.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    rel_parts = target.relative_to(root).parts
    if any(p in EXCLUDE_DIRS for p in rel_parts) or target.name in EXCLUDE_FILES or (
        target.name.startswith(".env") and target.name != ".env.example"
    ):
        raise HTTPException(status_code=403, detail="Access to this file is restricted.")

    content = target.read_text(encoding="utf-8", errors="replace")
    ext = ".example" if target.name == ".env.example" else target.suffix.lower()
    return {
        "path": str(target.relative_to(root)).replace("\\", "/"),
        "name": target.name,
        "language": LANG_MAP.get(ext, "text"),
        "lines": len(content.splitlines()),
        "bytes": int(target.stat().st_size),
        "content": content,
    }


@router.get("/download")
def api_download_code_zip(actor_role: str = Query(default="Analyst")):
    buf = io.BytesIO()
    count = 0
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in _iter_project_files(include_binary_assets=True):
            rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            zf.write(path, arcname=f"amazon-review-intelligence/{rel}")
            count += 1

    zip_bytes = buf.getvalue()
    log_event(
        action="source_code_downloaded",
        module="Source Code",
        actor_role=actor_role,
        details={"files_included": count, "bytes": len(zip_bytes)},
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="amazon-review-intelligence-source.zip"'
        },
    )
