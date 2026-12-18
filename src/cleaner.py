# -*- coding: utf-8 -*-
"""元数据清洗与质量标注模块。

针对 geodata-teaching.db 中的真实元数据缺陷进行只读清洗与标记：
1. 清理 description 中的 HTML 标签、HTML 实体与多余换行/空白；
2. 标记可能命中 1000 字符截断上限的描述；
3. 安全解析 JSON 字段（keywords / providers / distributions）；
4. 统计重复标题组，仅标记“可能重复”，不做自动合并；
5. 校验 spatial_bbox 合法性，标记时间/许可/可达性等边界信息。
"""
import html
import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: Optional[str]) -> str:
    """去除 HTML 标签、反转义 HTML 实体并规范化空白字符。"""
    if not text:
        return ""
    s = html.unescape(str(text))
    s = _HTML_TAG_RE.sub(" ", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def safe_json_loads(raw: Any) -> List[Any]:
    """安全解析 JSON 数组字段，非法 JSON 或空值返回空列表。"""
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if not isinstance(raw, str):
        return []
    s = raw.strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, TypeError):
        return []


def parse_keywords(raw: Any) -> List[str]:
    """解析并清洗关键词列表，保持顺序去重。"""
    items = safe_json_loads(raw)
    seen = set()
    out: List[str] = []
    for item in items:
        kw = clean_text(str(item))
        if not kw:
            continue
        key = kw.lower()
        if key not in seen:
            seen.add(key)
            out.append(kw)
    return out


def parse_providers(raw: Any) -> List[str]:
    """解析提供者列表。"""
    items = safe_json_loads(raw)
    out: List[str] = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name") or item.get("label") or ""
        else:
            name = str(item)
        name = clean_text(name)
        if name:
            out.append(name)
    return out


def parse_distributions(raw: Any) -> List[Dict[str, Any]]:
    """解析分发链接列表，提取 url / format / size_bytes。"""
    items = safe_json_loads(raw)
    out: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict) and item.get("url"):
            out.append({
                "url": str(item.get("url", "")).strip(),
                "format": str(item.get("format") or "").strip(),
                "size_bytes": item.get("size_bytes"),
            })
    return out


def validate_bbox(raw_bbox: Optional[str]) -> Tuple[Optional[List[float]], str]:
    """校验 spatial_bbox 是否合法。返回 (parsed_bbox_or_none, status)。"""
    if not raw_bbox or str(raw_bbox).strip().lower() in ("", "[]", "null", "none"):
        return None, "missing"
    try:
        vals = json.loads(raw_bbox) if isinstance(raw_bbox, str) else raw_bbox
        if not isinstance(vals, list) or len(vals) != 4:
            return None, "invalid_format"
        minx, miny, maxx, maxy = [float(v) for v in vals]
    except (ValueError, TypeError):
        return None, "invalid_format"

    if minx > maxx or miny > maxy:
        return [minx, miny, maxx, maxy], "inverted"
    if minx < -180 or maxx > 180 or miny < -90 or maxy > 90:
        return [minx, miny, maxx, maxy], "out_of_bounds"
    return [minx, miny, maxx, maxy], "valid"


def normalize_title_key(title: Optional[str]) -> str:
    """生成用于检测重复标题的标准化键。"""
    return clean_text(title).lower()


def clean_records(raw_rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """批量清洗原始数据集记录，并统计清洗与数据质量指标。"""
    title_counts = Counter(normalize_title_key(r.get("title")) for r in raw_rows)

    stats = {
        "total": len(raw_rows),
        "html_cleaned": 0,
        "newline_cleaned": 0,
        "truncated_desc": 0,
        "missing_desc": 0,
        "missing_keywords": 0,
        "duplicate_title_records": 0,
        "invalid_bbox": 0,
    }

    cleaned: List[Dict[str, Any]] = []
    for row in raw_rows:
        raw_title = row.get("title") or ""
        raw_desc = row.get("description") or ""

        if _HTML_TAG_RE.search(raw_desc):
            stats["html_cleaned"] += 1
        if "\n" in raw_desc or "\r" in raw_desc or "\n" in raw_title:
            stats["newline_cleaned"] += 1

        title_clean = clean_text(raw_title)
        desc_clean = clean_text(raw_desc)
        is_truncated = len(raw_desc.strip()) >= 995
        if not desc_clean:
            stats["missing_desc"] += 1
        elif is_truncated:
            stats["truncated_desc"] += 1

        keywords_list = parse_keywords(row.get("keywords"))
        if not keywords_list:
            stats["missing_keywords"] += 1

        providers_list = parse_providers(row.get("providers"))
        distributions_list = parse_distributions(row.get("distributions"))
        bbox_vals, bbox_status = validate_bbox(row.get("spatial_bbox"))
        if bbox_status in ("invalid_format", "inverted", "out_of_bounds"):
            stats["invalid_bbox"] += 1

        tkey = normalize_title_key(raw_title)
        dup_count = title_counts.get(tkey, 1) if tkey else 1
        if dup_count > 1:
            stats["duplicate_title_records"] += 1

        cleaned.append({
            "id": row["id"],
            "title": title_clean,
            "description": desc_clean,
            "keywords": keywords_list,
            "keywords_text": " ; ".join(keywords_list),
            "providers": providers_list,
            "providers_text": " ; ".join(providers_list),
            "data_type": row.get("data_type") or "",
            "source_adapter": row.get("source_adapter") or "",
            "source_url": row.get("source_url") or "",
            "doi": row.get("doi") or "",
            "spatial_bbox": bbox_vals,
            "bbox_status": bbox_status,
            "temporal_start": row.get("temporal_start") or "",
            "temporal_end": row.get("temporal_end") or "",
            "license": row.get("license") or "",
            "accessibility": row.get("accessibility") or "未验证",
            "last_checked_at": row.get("last_checked_at") or "",
            "distributions": distributions_list,
            "importance_score": float(row.get("importance_score") or 0.0),
            "is_core": int(row.get("is_core") or 0),
            "is_truncated_desc": is_truncated,
            "duplicate_title_count": dup_count,
        })

    return cleaned, stats
