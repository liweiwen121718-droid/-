# -*- coding: utf-8 -*-
"""地学开放数据目录中英检索系统 Web 服务（FastAPI）。"""
import json
import os
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.fts_engine import DEFAULT_INDEX_DB, FTSIndexEngine
from src.hybrid_engine import UnifiedSearchEngine

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
EVAL_REPORT_JSON = os.path.join(PROJECT_ROOT, "eval", "eval_results.json")

app = FastAPI(title="地学开放数据中英检索系统", version="1.0.0")
engine = UnifiedSearchEngine(index_db_path=DEFAULT_INDEX_DB)


@app.on_event("startup")
def startup_ensure_index():
    """启动时确保 FTS5 索引已构建，若向量已存在则预热加载。"""
    fts = FTSIndexEngine(DEFAULT_INDEX_DB)
    if not fts.exists():
        fts.build()
    if engine.semantic.index_exists():
        engine.semantic._load_vectors()


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, description="检索词（支持中文、英文、缩写或地名）"),
    mode: str = Query("hybrid", description="检索模式: naive / glossary_fts / semantic / hybrid"),
    limit: int = Query(20, ge=1, le=50),
    data_type: Optional[str] = Query(None, description="可选学科过滤"),
):
    dt = data_type.strip() if data_type and data_type.strip() else None
    return engine.search(query=q, mode=mode, limit=limit, data_type=dt)


@app.get("/api/compare")
def api_compare(
    q: str = Query(..., min_length=1),
    limit: int = Query(5, ge=1, le=20),
    data_type: Optional[str] = Query(None),
):
    """同一查询下并行返回四种模式的前 K 条结果，便于直观对比。"""
    dt = data_type.strip() if data_type and data_type.strip() else None
    modes = ["naive", "glossary_fts", "semantic", "hybrid"]
    out = {}
    for m in modes:
        if m in ("semantic", "hybrid") and not engine.semantic.index_exists():
            out[m] = {"mode": m, "error": "向量索引尚未构建", "results": []}
        else:
            out[m] = engine.search(query=q, mode=m, limit=limit, data_type=dt)
    return {"query": q, "modes": out}


@app.get("/api/stats")
def api_stats():
    """返回索引与数据质量概览。"""
    import sqlite3
    con = sqlite3.connect(DEFAULT_INDEX_DB)
    con.row_factory = sqlite3.Row
    try:
        total = con.execute("SELECT COUNT(*) FROM datasets_clean").fetchone()[0]
        by_topic = [
            {"data_type": r["data_type"], "count": r["cnt"]}
            for r in con.execute("SELECT data_type, COUNT(*) AS cnt FROM datasets_clean GROUP BY data_type ORDER BY cnt DESC")
        ]
        dup_groups = con.execute(
            "SELECT COUNT(*) FROM (SELECT title FROM datasets_clean GROUP BY LOWER(title) HAVING COUNT(*) > 1)"
        ).fetchone()[0]
        truncated = con.execute("SELECT COUNT(*) FROM datasets_clean WHERE is_truncated_desc = 1").fetchone()[0]
        no_license = con.execute("SELECT COUNT(*) FROM datasets_clean WHERE COALESCE(license,'') = ''").fetchone()[0]
    finally:
        con.close()

    return {
        "total_records": total,
        "semantic_ready": engine.semantic.index_exists(),
        "duplicate_title_groups": dup_groups,
        "truncated_descriptions": truncated,
        "missing_license": no_license,
        "topics": by_topic,
    }


@app.get("/api/eval_summary")
def api_eval_summary():
    """如果已运行评测，返回评测汇总 JSON。"""
    if not os.path.exists(EVAL_REPORT_JSON):
        return {"available": False}
    with open(EVAL_REPORT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"available": True, "summary": data.get("summary", {}), "by_category": data.get("by_category", {})}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
