# -*- coding: utf-8 -*-
"""基于 intfloat/multilingual-e5-small 的多语言语义检索引擎。

按照 Multilingual E5 模型规范：
- 索引文档文本添加 "passage: " 前缀
- 检索查询文本添加 "query: " 前缀
- 输出 L2 归一化向量，使用余弦相似度（内积）排序
"""
import json
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from src.fts_engine import DEFAULT_INDEX_DB, FTSIndexEngine

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EMB_PATH = os.path.join(PROJECT_ROOT, "data", "embeddings_e5_small.npy")
DEFAULT_IDS_PATH = os.path.join(PROJECT_ROOT, "data", "embedding_ids.json")
DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-small"


def _compose_passage(row: Dict[str, Any]) -> str:
    """将清洗后的标题、关键词与摘要组合为待编码文本。"""
    parts = [f"Title: {row.get('title', '')}"]
    if row.get("keywords_text"):
        parts.append(f"Keywords: {row['keywords_text']}")
    if row.get("data_type"):
        parts.append(f"Topic: {row['data_type'].replace('_', ' ')}")
    if row.get("description"):
        parts.append(f"Description: {row['description']}")
    return "passage: " + " | ".join(parts)


class SemanticEngine:
    """多语言语义向量检索引擎。"""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        emb_path: str = DEFAULT_EMB_PATH,
        ids_path: str = DEFAULT_IDS_PATH,
        index_db_path: str = DEFAULT_INDEX_DB,
    ):
        self.model_name = model_name
        self.emb_path = emb_path
        self.ids_path = ids_path
        self.fts = FTSIndexEngine(index_db_path)
        self._model = None
        self._embeddings: Optional[np.ndarray] = None
        self._ids: Optional[List[str]] = None

    def index_exists(self) -> bool:
        return os.path.exists(self.emb_path) and os.path.exists(self.ids_path)

    def _get_model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            try:
                self._model = SentenceTransformer(self.model_name, device=device, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=device)
        return self._model

    def _load_vectors(self):
        if self._embeddings is None or self._ids is None:
            if not self.index_exists():
                raise FileNotFoundError(
                    f"向量索引不存在: {self.emb_path}，请先运行 build_index()。"
                )
            self._embeddings = np.load(self.emb_path, mmap_mode="r")
            with open(self.ids_path, "r", encoding="utf-8") as f:
                self._ids = json.load(f)

    def build_index(self, batch_size: int = 128, force: bool = False) -> Dict[str, Any]:
        """对清洗后的全部记录进行离线向量编码并保存。"""
        if self.index_exists() and not force:
            return {"status": "already_exists", "emb_path": self.emb_path}

        if not self.fts.exists():
            self.fts.build()

        rows = self.fts.get_all_for_encoding()
        passages = [_compose_passage(r) for r in rows]
        ids = [r["id"] for r in rows]

        os.makedirs(os.path.dirname(self.emb_path), exist_ok=True)
        t0 = time.perf_counter()
        model = self._get_model()
        emb = model.encode(
            passages,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        emb = np.asarray(emb, dtype=np.float32)

        np.save(self.emb_path, emb)
        with open(self.ids_path, "w", encoding="utf-8") as f:
            json.dump(ids, f)

        self._embeddings = emb
        self._ids = ids
        elapsed = time.perf_counter() - t0
        return {
            "status": "built",
            "count": len(ids),
            "shape": list(emb.shape),
            "elapsed_sec": round(elapsed, 2),
            "emb_path": self.emb_path,
        }

    def search(
        self,
        query: str,
        limit: int = 20,
        data_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """执行多语言语义检索。"""
        q = (query or "").strip()
        if not q:
            return []

        self._load_vectors()
        model = self._get_model()
        q_vec = model.encode(
            [f"query: {q}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32)

        # 计算全库余弦相似度
        scores = np.asarray(self._embeddings @ q_vec, dtype=np.float32)

        # 若有学科过滤，先多取候选再过滤
        top_k = min(len(scores), limit * 8 if data_type else limit)
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        cand_ids = [self._ids[int(i)] for i in top_idx]
        cand_scores = {self._ids[int(i)]: float(scores[int(i)]) for i in top_idx}
        records_map = self.fts.get_by_ids(cand_ids)

        results: List[Dict[str, Any]] = []
        for cid in cand_ids:
            rec = records_map.get(cid)
            if not rec:
                continue
            if data_type and rec.get("data_type") != data_type:
                continue
            rec["score"] = round(cand_scores[cid], 4)
            rec["match_type"] = "semantic_e5"
            results.append(rec)
            if len(results) >= limit:
                break

        return results
