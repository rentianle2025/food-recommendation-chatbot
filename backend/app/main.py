"""
FastAPI应用入口
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from .core.config import settings
from .api.recipes import router as recipes_router
from .api.conversation import router as conversation_router

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log', encoding='utf-8')
    ],
    force=True,
)

logger = logging.getLogger(__name__)

# 创建 FastAPI 应用（挂载 lifespan 以便启动/关闭时打日志）
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期：启动时打配置日志，关闭时打提示。"""
    logger.info("=" * 60)
    logger.info("启动 %s v%s | 模型=%s | Ollama=%s", settings.APP_TITLE, settings.APP_VERSION, settings.DEFAULT_MODEL, settings.OLLAMA_BASE_URL)
    logger.info("=" * 60)
    yield
    logger.info("正在关闭应用...")

app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description=settings.APP_DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(recipes_router)
app.include_router(conversation_router)

@app.get("/")
async def root():
    """根路径：返回服务信息与可用接口。"""
    return {
        "service": settings.APP_TITLE,
        "version": settings.APP_VERSION,
        "description": settings.APP_DESCRIPTION,
        "endpoints": {
            "api_docs": "/docs",
            "recipes": "/api/recipes",
            "conversation": "/api/conversation"
        },
        "config": {
            "model": settings.DEFAULT_MODEL,
            "ollama_url": settings.OLLAMA_BASE_URL
        }
    }

if __name__ == "__main__":
    logger.info("启动 %s，地址 http://0.0.0.0:8000，文档 /docs", settings.APP_TITLE)
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)