# 美食推荐聊天机器人

基于 RAG（检索增强生成）和 Ollama 的智能美食推荐系统，支持多轮对话和个性化推荐。

## 使用演示

下面是一次完整的推荐流程，从收集需求到初步推荐，再到确认后查看整桌介绍与某道菜的详细做法。

**① 收集需求** — 助手依次询问人数、几菜几汤、忌口、偏好；用户可任意顺序回答，步骤会实时打勾。

![步骤收集与初步推荐](docs/demo-1-step.png)

**② 确认推荐** — 根据「3 人 / 4 菜 1 汤 / 川菜 / 无忌口」给出初步推荐列表；用户说「没问题」后进入整桌介绍。

![确认与整桌介绍](docs/demo-2-confirm.png)

**③ 整桌介绍与菜谱详情** — 先概括本桌搭配，再按顺序逐道用菜谱描述介绍；需要某道菜的详细做法时，说菜名或序号即可查看食材与步骤。

![某道菜详细做法](docs/demo-3-recipe.png)

---

## 功能特性

- 🍽️ **智能推荐**：根据人数、菜数、忌口、偏好推荐菜谱
- 💬 **多轮对话**：灵活的对话流程，不强调顺序
- 🔍 **语义搜索**：基于向量数据库的语义搜索
- 🎯 **个性化**：支持忌口和偏好设置
- 🌐 **现代化 UI**：React + TypeScript 前端界面

## 技术栈

### 后端
- FastAPI - Web 框架
- ChromaDB - 向量数据库
- Ollama - 本地 LLM（qwen2.5:7b）
- Sentence Transformers - 文本嵌入

### 前端
- React + TypeScript
- Vite - 构建工具
- Axios - HTTP 客户端

## 快速开始

### 前置要求

1. Python 3.9+
2. Node.js 16+
3. Ollama（本地运行）

### 安装 Ollama

```bash
# macOS
brew install ollama

# 或访问 https://ollama.ai 下载
```

### 启动 Ollama 并下载模型

```bash
# 启动 Ollama 服务
ollama serve

# 在另一个终端下载模型
ollama pull qwen2.5:7b
```

### 后端设置

```bash
cd backend

# 创建虚拟环境
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 导入菜谱数据到向量数据库
python load_remote_recipes_to_vector_db.py

# 启动后端服务
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 前端设置

```bash
cd frontend

# 安装依赖
npm install

# 启动开发服务器
npm run dev
```

访问 http://localhost:5173 查看应用。

## 项目结构

```
food-chatbot/
├── backend/                 # 后端服务
│   ├── app/
│   │   ├── api/            # API 路由
│   │   ├── core/           # 核心配置
│   │   ├── models/         # 数据模型
│   │   └── services/       # 业务逻辑
│   ├── chroma_db/          # 向量数据库存储
│   └── requirements.txt    # Python 依赖
├── frontend/                # 前端应用
│   └── src/
│       └── components/     # React 组件
└── README.md
```

## API 文档

启动后端后，访问 http://localhost:8000/docs 查看 Swagger API 文档。

## 配置说明

### 后端配置 (`backend/app/core/config.py`)

- `EMBEDDING_MODEL`: 嵌入模型（空字符串使用 Chroma 默认）
- `DEFAULT_MODEL`: Ollama 模型名称
- `OLLAMA_BASE_URL`: Ollama 服务地址

## 开发日志

详见 `开发日志.md`

## License

MIT

## 致谢

本项目使用的菜谱数据来源于 [HowToCook](https://github.com/Anduin2017/HowToCook)，感谢 [Anduin2017](https://github.com/Anduin2017) 及其贡献者们提供的优质开源菜谱数据。
