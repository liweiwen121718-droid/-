# -*- coding: utf-8 -*-
"""统一检索引擎与多路融合（RRF）模块。

支持四种检索模式：
1. naive      : 课程数据包自带朴素基线（geodata.naive_search）
2. glossary_fts: 清洗后元数据 + 中英术语/地名/缩写扩展 + FTS5/BM25
3. semantic   : 多语言语义模型（intfloat/multilingual-e5-small）余弦检索
4. hybrid     : 词项（glossary_fts）与语义（semantic）倒数排名融合（RRF）
"""
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from src.fts_engine import DEFAULT_INDEX_DB, FTSIndexEngine, resolve_raw_data_dir
from src.semantic_engine import SemanticEngine

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = resolve_raw_data_dir(PROJECT_ROOT)
if RAW_DATA_DIR not in sys.path:
    sys.path.insert(0, RAW_DATA_DIR)
import geodata  # noqa: E402


def _normalize_naive_row(r: Dict[str, Any]) -> Dict[str, Any]:
    """将 geodata.naive_search 的原始行转换为统一输出格式。"""
    def _safe_json(val):
        if isinstance(val, list):
            return val
        try:
            return json.loads(val) if val else []
        except (ValueError, TypeError):
            return []

    bbox = None
    if r.get("spatial_bbox"):
        try:
            bbox = json.loads(r["spatial_bbox"])
        except (ValueError, TypeError):
            bbox = None

    return {
        "id": r["id"],
        "title": r.get("title") or "",
        "description": r.get("description") or "",
        "keywords": _safe_json(r.get("keywords")),
        "providers": _safe_json(r.get("providers")),
        "data_type": r.get("data_type") or "",
        "source_adapter": r.get("source_adapter") or "",
        "source_url": r.get("source_url") or "",
        "doi": r.get("doi") or "",
        "spatial_bbox": bbox,
        "bbox_status": "raw",
        "temporal_start": r.get("temporal_start") or "",
        "temporal_end": r.get("temporal_end") or "",
        "license": r.get("license") or "",
        "accessibility": r.get("accessibility") or "未验证",
        "last_checked_at": r.get("last_checked_at") or "",
        "distributions": _safe_json(r.get("distributions")),
        "importance_score": float(r.get("importance_score") or 0.0),
        "is_core": int(r.get("is_core") or 0),
        "is_truncated_desc": len((r.get("description") or "").strip()) >= 995,
        "duplicate_title_count": 1,
        "score": float(r.get("_hits") or 0),
        "match_type": "naive_like",
    }


class UnifiedSearchEngine:
    """统一检索门面类，便于 Web API 与评测脚本调用。"""

    def __init__(self, index_db_path: str = DEFAULT_INDEX_DB):
        self.fts = FTSIndexEngine(index_db_path)
        self.semantic = SemanticEngine(index_db_path=index_db_path)

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        limit: int = 20,
        data_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        q = (query or "").strip()
        if not q:
            return {"query": q, "mode": mode, "elapsed_ms": 0.0, "expansion": None, "results": []}

        if mode == "naive":
            raw_hits = geodata.naive_search(q, limit=limit * 3 if data_type else limit)
            rows = [_normalize_naive_row(r) for r in raw_hits]
            if data_type:
                rows = [r for r in rows if r["data_type"] == data_type]
            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "query": q,
                "mode": mode,
                "elapsed_ms": round(elapsed, 2),
                "expansion": None,
                "results": rows[:limit],
            }

        if mode == "raw_fts":
            rows = self.fts.search_raw_fts(q, limit=limit, data_type=data_type)
            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "query": q,
                "mode": mode,
                "elapsed_ms": round(elapsed, 2),
                "expansion": None,
                "results": rows,
            }

        if mode == "glossary_fts":
            out = self.fts.search_glossary_fts(q, limit=limit, data_type=data_type)
            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "query": q,
                "mode": mode,
                "elapsed_ms": round(elapsed, 2),
                "expansion": out["expansion"],
                "results": out["hits"],
            }

        if mode == "semantic":
            if not self.semantic.index_exists():
                elapsed = (time.perf_counter() - t0) * 1000
                return {
                    "query": q,
                    "mode": mode,
                    "actual_mode": mode,
                    "elapsed_ms": round(elapsed, 2),
                    "expansion": None,
                    "notice": "向量索引尚未构建，请运行 python scripts/build_all.py，或切换至「词项+术语表 (FTS5)」模式。",
                    "results": [],
                }
            rows = self.semantic.search(q, limit=limit, data_type=data_type)
            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "query": q,
                "mode": mode,
                "elapsed_ms": round(elapsed, 2),
                "expansion": None,
                "results": rows,
            }

        if mode == "hybrid":
            if not self.semantic.index_exists():
                out = self.fts.search_glossary_fts(q, limit=limit, data_type=data_type)
                elapsed = (time.perf_counter() - t0) * 1000
                return {
                    "query": q,
                    "mode": mode,
                    "actual_mode": "glossary_fts",
                    "elapsed_ms": round(elapsed, 2),
                    "expansion": out["expansion"],
                    "notice": "向量索引尚未构建，混合检索已自动降级为「词项+术语表 (FTS5)」检索。",
                    "results": out["hits"],
                }
            pool_n = max(limit * 3, 50)
            fts_out = self.fts.search_glossary_fts(q, limit=pool_n, data_type=data_type)
            fts_hits = fts_out["hits"]
            sem_hits = self.semantic.search(q, limit=pool_n, data_type=data_type)

            rrf_k = 60.0
            fused_scores: Dict[str, float] = {}
            record_map: Dict[str, Dict[str, Any]] = {}
            sources_map: Dict[str, List[str]] = {}

            for rank, item in enumerate(fts_hits, start=1):
                rid = item["id"]
                fused_scores[rid] = fused_scores.get(rid, 0.0) + 1.0 / (rrf_k + rank)
                record_map[rid] = item
                sources_map.setdefault(rid, []).append(f"FTS#{rank}")

            for rank, item in enumerate(sem_hits, start=1):
                rid = item["id"]
                fused_scores[rid] = fused_scores.get(rid, 0.0) + 0.35 / (rrf_k + rank)
                if rid not in record_map:
                    record_map[rid] = item
                sources_map.setdefault(rid, []).append(f"SEM#{rank}")

            ranked_ids = sorted(fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True)[:limit]
            results: List[Dict[str, Any]] = []
            for rid in ranked_ids:
                rec = dict(record_map[rid])
                srcs = sources_map[rid]
                rec["score"] = round(fused_scores[rid], 5)
                if len(srcs) >= 2:
                    rec["match_type"] = f"both ({' + '.join(srcs)})"
                elif srcs[0].startswith("FTS"):
                    rec["match_type"] = f"lexical ({srcs[0]})"
                else:
                    rec["match_type"] = f"semantic ({srcs[0]})"
                results.append(rec)

            elapsed = (time.perf_counter() - t0) * 1000
            return {
                "query": q,
                "mode": mode,
                "elapsed_ms": round(elapsed, 2),
                "expansion": fts_out["expansion"],
                "results": results,
            }

        raise ValueError(f"未知检索模式: {mode}")
