# -*- coding: utf-8 -*-
"""一键构建 FTS5 词项索引与 Multilingual-E5-Small 向量索引。"""
import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.fts_engine import FTSIndexEngine
from src.semantic_engine import SemanticEngine


def main():
    parser = argparse.ArgumentParser(description="构建地学开放数据检索索引")
    parser.add_argument("--force", action="store_true", help="强制重建已有索引")
    parser.add_argument("--fts-only", action="store_true", help="仅构建清洗与 FTS5 索引，跳过向量编码")
    parser.add_argument("--batch-size", type=int, default=128, help="向量编码批大小")
    args = parser.parse_args()

    print("[1/2] 构建清洗后元数据与 SQLite FTS5 索引...")
    fts = FTSIndexEngine()
    fts_res = fts.build(force=args.force)
    print("  ->", fts_res)

    if args.fts_only:
        print("[2/2] 已跳过向量索引构建（--fts-only）。")
        return

    print("[2/2] 下载/加载 multilingual-e5-small 并编码 20,000 条记录...")
    sem = SemanticEngine()
    sem_res = sem.build_index(batch_size=args.batch_size, force=args.force)
    print("  ->", sem_res)
    print("全部索引构建完成。")


if __name__ == "__main__":
    main()
