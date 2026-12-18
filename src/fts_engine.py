# -*- coding: utf-8 -*-
"""基于 SQLite FTS5 + BM25 的清洗后元数据与中英术语扩展检索引擎。"""
import json
import os
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional

from src.cleaner import clean_records
from src.glossary import expand_query

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_INDEX_DB = os.path.join(PROJECT_ROOT, "data", "search_index.db")


def resolve_raw_data_dir(project_root: str = PROJECT_ROOT) -> str:
    """定位原始教学数据包目录，兼容中文目录名异常或被重命名的情况。"""
    preferred = os.path.join(project_root, "工程实训数据包-v1.0")
    if os.path.isfile(os.path.join(preferred, "geodata-teaching.db")):
        return preferred
    for entry in sorted(os.listdir(project_root)):
        candidate = os.path.join(project_root, entry)
        if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "geodata-teaching.db")) and os.path.isfile(os.path.join(candidate, "geodata.py")):
            return candidate
    return preferred


RAW_DATA_DIR = resolve_raw_data_dir(PROJECT_ROOT)

if RAW_DATA_DIR not in sys.path:
    sys.path.insert(0, RAW_DATA_DIR)
import geodata  # noqa: E402


def _quote_fts_term(term: str) -> str:
    """将词项安全转义为 FTS5 查询表达式，多词短语加双引号。"""
    t = term.strip().replace('"', ' ')
    if not t:
        return ""
    if " " in t or "-" in t or "." in t:
        return f'"{t}"'
    return f'"{t}"'


def _build_group_or(terms: List[str]) -> str:
    """将一组同义词拼成 FTS5 OR 子句。"""
    quoted = [_quote_fts_term(t) for t in terms if _quote_fts_term(t)]
    if not quoted:
        return ""
    if len(quoted) == 1:
        return quoted[0]
    return "(" + " OR ".join(quoted) + ")"


class FTSIndexEngine:
    """SQLite FTS5/BM25 检索引擎。"""

    def __init__(self, index_db_path: str = DEFAULT_INDEX_DB):
        self.index_db_path = index_db_path

    def exists(self) -> bool:
        return os.path.exists(self.index_db_path)

    def build(self, raw_db_path: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        """从只读原始库读取 20,000 条记录，清洗后构建本地 FTS5 索引库。"""
        if self.exists() and not force:
            return {"status": "already_exists", "path": self.index_db_path}

        os.makedirs(os.path.dirname(self.index_db_path), exist_ok=True)
        t0 = time.perf_counter()

        con_raw = geodata.connect(raw_db_path)
        try:
            raw_rows = [dict(r) for r in con_raw.execute("SELECT * FROM datasets")]
        finally:
            con_raw.close()

        cleaned, stats = clean_records(raw_rows)

        if os.path.exists(self.index_db_path):
            os.remove(self.index_db_path)

        con = sqlite3.connect(self.index_db_path)
        try:
            con.execute("""
                CREATE TABLE datasets_clean (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT,
                    keywords_json TEXT,
                    keywords_text TEXT,
                    providers_json TEXT,
                    providers_text TEXT,
                    data_type TEXT,
                    source_adapter TEXT,
                    source_url TEXT,
                    doi TEXT,
                    spatial_bbox_json TEXT,
                    bbox_status TEXT,
                    temporal_start TEXT,
                    temporal_end TEXT,
                    license TEXT,
                    accessibility TEXT,
                    last_checked_at TEXT,
                    distributions_json TEXT,
                    importance_score REAL,
                    is_core INTEGER,
                    is_truncated_desc INTEGER,
                    duplicate_title_count INTEGER
                )
            """)
            con.execute("""
                CREATE VIRTUAL TABLE datasets_fts USING fts5(
                    id UNINDEXED,
                    title,
                    keywords_text,
                    description,
                    providers_text,
                    data_type,
                    tokenize='unicode61'
                )
            """)

            clean_params = []
            fts_params = []
            for r in cleaned:
                clean_params.append((
                    r["id"],
                    r["title"],
                    r["description"],
                    json.dumps(r["keywords"], ensure_ascii=False),
                    r["keywords_text"],
                    json.dumps(r["providers"], ensure_ascii=False),
                    r["providers_text"],
                    r["data_type"],
                    r["source_adapter"],
                    r["source_url"],
                    r["doi"],
                    json.dumps(r["spatial_bbox"]) if r["spatial_bbox"] is not None else "",
                    r["bbox_status"],
                    r["temporal_start"],
                    r["temporal_end"],
                    r["license"],
                    r["accessibility"],
                    r["last_checked_at"],
                    json.dumps(r["distributions"], ensure_ascii=False),
                    r["importance_score"],
                    r["is_core"],
                    1 if r["is_truncated_desc"] else 0,
                    r["duplicate_title_count"],
                ))
                fts_params.append((
                    r["id"],
                    r["title"],
                    r["keywords_text"],
                    r["description"],
                    r["providers_text"],
                    r["data_type"],
                ))

            con.executemany(
                "INSERT INTO datasets_clean VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                clean_params,
            )
            con.executemany(
                "INSERT INTO datasets_fts (id, title, keywords_text, description, providers_text, data_type) VALUES (?,?,?,?,?,?)",
                fts_params,
            )
            con.execute("CREATE INDEX idx_clean_datatype ON datasets_clean(data_type)")
            con.commit()
        finally:
            con.close()

        elapsed = time.perf_counter() - t0
        return {
            "status": "built",
            "path": self.index_db_path,
            "elapsed_sec": round(elapsed, 3),
            "stats": stats,
        }

    def _connect(self) -> sqlite3.Connection:
        if not self.exists():
            raise FileNotFoundError(f"索引库不存在: {self.index_db_path}，请先运行 build()。")
        con = sqlite3.connect(self.index_db_path)
        con.row_factory = sqlite3.Row
        return con

    @staticmethod
    def _hydrate_row(r: sqlite3.Row, score: float, match_type: str = "") -> Dict[str, Any]:
        d = dict(r)
        d["keywords"] = json.loads(d.pop("keywords_json") or "[]")
        d["providers"] = json.loads(d.pop("providers_json") or "[]")
        d["distributions"] = json.loads(d.pop("distributions_json") or "[]")
        bbox_raw = d.pop("spatial_bbox_json", "")
        d["spatial_bbox"] = json.loads(bbox_raw) if bbox_raw else None
        d["score"] = round(float(score), 4)
        d["match_type"] = match_type
        return d

    def get_all_for_encoding(self) -> List[Dict[str, Any]]:
        """返回清洗后的全部记录（用于离线向量编码）。"""
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT id, title, keywords_text, description, data_type FROM datasets_clean ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def get_by_ids(self, ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """按 ID 批量获取清洗后的完整记录。"""
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        con = self._connect()
        try:
            rows = con.execute(
                f"SELECT * FROM datasets_clean WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
            return {r["id"]: self._hydrate_row(r, 0.0) for r in rows}
        finally:
            con.close()

    def search_raw_fts(self, query: str, limit: int = 20, data_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """纯 FTS5 BM25 检索（不做中文术语表扩展，可用于英文查询或对照参考）。"""
        tokens = [t for t in query.replace(",", " ").split() if t.strip()]
        if not tokens:
            return []

        and_expr = " AND ".join(_quote_fts_term(t) for t in tokens if _quote_fts_term(t))
        or_expr = " OR ".join(_quote_fts_term(t) for t in tokens if _quote_fts_term(t))
        return self._run_two_stage_fts(and_expr, or_expr, limit=limit, data_type=data_type)

    def search_glossary_fts(self, query: str, limit: int = 20, data_type: Optional[str] = None) -> Dict[str, Any]:
        """中文术语/地名/缩写扩展 + FTS5 BM25 检索。"""
        exp = expand_query(query)
        groups: List[List[str]] = list(exp["expanded_groups"])

        # 如果查询中含有原始中文词（可能命中那 9 条中文记录），也作为备选 OR 项
        raw_q = exp["raw_query"]
        group_clauses = [_build_group_or(g) for g in groups if _build_group_or(g)]

        if not group_clauses:
            # 无术语表命中时，退回原始词 FTS5 查询（仅对英文或中文库内记录有效）
            hits = self.search_raw_fts(raw_q, limit=limit, data_type=data_type)
            return {"expansion": exp, "hits": hits}

        and_expr = " AND ".join(group_clauses)
        # 并集表达式包含所有展开词 + 原始查询（如中文）
        all_terms: List[str] = []
        for g in groups:
            all_terms.extend(g)
        if exp["unmatched_zh"]:
            all_terms.extend(exp["unmatched_zh"])
        or_expr = _build_group_or(list(dict.fromkeys(all_terms)))

        hits = self._run_two_stage_fts(and_expr, or_expr, limit=limit, data_type=data_type)
        return {"expansion": exp, "hits": hits}

    def _run_two_stage_fts(
        self,
        and_expr: str,
        or_expr: str,
        limit: int = 20,
        data_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """先执行严格组间 AND 检索，不足时再以 OR 检索补足。"""
        con = self._connect()
        results: List[Dict[str, Any]] = []
        seen_ids = set()

        def _exec(match_expr: str, tag: str, max_n: int, boost: float):
            if not match_expr or max_n <= 0:
                return
            where_dt = " AND c.data_type = ? " if data_type else ""
            params: List[Any] = [match_expr]
            if data_type:
                params.append(data_type)
            params.append(max_n)

            # bm25 返回负值，越小越相关；取 -bm25 转正
            sql = f"""
                SELECT c.*, (-bm25(datasets_fts, 5.0, 3.0, 1.5, 0.8, 1.0)) AS raw_bm25
                FROM datasets_fts f
                JOIN datasets_clean c ON f.id = c.id
                WHERE datasets_fts MATCH ? {where_dt}
                ORDER BY raw_bm25 DESC, c.importance_score DESC
                LIMIT ?
            """
            try:
                rows = con.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return
            for r in rows:
                if r["id"] in seen_ids:
                    continue
                seen_ids.add(r["id"])
                score = float(r["raw_bm25"]) + boost
                results.append(self._hydrate_row(r, score=score, match_type=tag))

        try:
            _exec(and_expr, "exact_all_groups", limit, boost=100.0)
            if len(results) < limit and or_expr and or_expr != and_expr:
                _exec(or_expr, "partial_group_or", limit * 2, boost=0.0)
        finally:
            con.close()

        return results[:limit]
