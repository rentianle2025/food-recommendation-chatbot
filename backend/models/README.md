# 模型存储目录

此目录用于存储本地 embedding 模型，避免使用 `~/.cache`（容易被清除）。

## 使用方法

### 方式 1：从 ~/.cache 复制模型到项目目录

如果模型已经下载到 `~/.cache/huggingface/hub/`，可以复制到项目目录：

```bash
# 创建模型目录
mkdir -p backend/models

# 复制模型（以 BAAI/bge-small-zh-v1.5 为例）
cp -r ~/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots/*/ backend/models/BAAI--bge-small-zh-v1.5/
```

### 方式 2：直接下载到项目目录

```python
from sentence_transformers import SentenceTransformer
import os

# 设置缓存目录为项目目录
os.environ['HF_HOME'] = os.path.join(os.path.dirname(__file__), 'models')
os.environ['TRANSFORMERS_CACHE'] = os.path.join(os.path.dirname(__file__), 'models')

# 下载模型
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
```

### 方式 3：手动下载并放置

1. 从 Hugging Face 下载模型文件
2. 解压到 `backend/models/<model_name>/` 目录
3. 确保包含以下文件：
   - `modules.json`
   - `config.json`
   - `pytorch_model.bin` 或 `model.safetensors`
   - `tokenizer.json` 等

## 目录结构

```
backend/models/
├── BAAI--bge-small-zh-v1.5/
│   ├── modules.json
│   ├── config.json
│   ├── pytorch_model.bin
│   └── ...
└── README.md
```

## 配置

在 `backend/app/core/config.py` 中设置：

```python
EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"  # 会自动查找项目目录和 ~/.cache
```

系统会按以下顺序查找：
1. `backend/models/<model_name>/` （项目目录，优先）
2. `~/.cache/huggingface/hub/models--<model_name>/snapshots/<hash>/` （系统缓存）
