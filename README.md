# 地学数据目录中中文术语与英文元数据的语义匹配及检索系统

- **小组成员**：李泽伟（组长，0.55）、蔡定炜（成员，0.45）
- **Git 仓库地址**：https://github.com/liweiwen121718-droid/-

本项目针对 20,000 条真实国际地学开放数据目录（`工程实训数据包-v1.0/geodata-teaching.db`），实现**中英跨语言地学数据集检索系统**，支持专业术语、缩写别名（如 `海表温度` ↔ `SST`）、地理区域（如 `西藏`、`青藏高原`、`北极`）及中文自然语言表达的精准匹配。

---

## 一、项目结构

```text
├── 工程实训数据包-v1.0/          # 原始教学数据包（只读，不做任何修改）
├── src/
│   ├── cleaner.py               # 元数据清洗（HTML标签、换行、截断标记、重复标题提示、bbox校验）
│   ├── glossary.py              # 中英地学术语、缩写、地名与同义表达词表及查询扩展
│   ├── fts_engine.py            # SQLite FTS5 + BM25 词项检索引擎
│   ├── semantic_engine.py       # Multilingual-E5-Small 多语言语义向量检索引擎
│   └── hybrid_engine.py         # 统一检索接口与加权 RRF 混合排序（含朴素基线封装）
├── app/
│   ├── server.py                # FastAPI 后端服务
│   └── static/index.html        # 单页 Web 检索与四模式同屏对比界面
├── scripts/
│   └── build_all.py             # 一键构建 FTS5 索引与向量索引
├── requirements.txt
└── README.md
```

---

## 二、环境安装与一键运行（换台机器复现指南）

### 1. 创建虚拟环境并安装依赖

要求 Python 3.10+（推荐 3.12）：

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 构建检索索引

> 若仓库根目录中数据包为压缩包 `工程实训数据包-v1.0.zip`，请先将其解压到当前目录（得到 `工程实训数据包-v1.0/` 文件夹）。

首次运行会自动只读加载 `工程实训数据包-v1.0/geodata-teaching.db`，清洗元数据并构建 `data/search_index.db`：

- **方式 A：仅构建词项检索索引（离线秒建，无需下载模型）**

```bash
python scripts/build_all.py --fts-only
```

- **方式 B：完整构建（含 `intfloat/multilingual-e5-small` 约 470 MB 向量编码）**

```bash
# 国内网络若访问 HuggingFace 较慢，可先设置镜像源：
# macOS/Linux: export HF_ENDPOINT=https://hf-mirror.com
# Windows PowerShell: $env:HF_ENDPOINT="https://hf-mirror.com"
python scripts/build_all.py
```

### 3. 启动 Web 检索界面

```bash
uvicorn app.server:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000` 即可使用（若仅构建了 FTS5 索引，默认的混合检索会自动安全降级为“词项+术语表 (FTS5)”模式，直接可用）。
