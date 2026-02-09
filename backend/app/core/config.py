"""
配置模块
"""
from typing import Dict, Any

class Settings:
    """应用配置"""
    
    # Ollama配置（本地运行免费，需先执行 ollama pull qwen2.5:7b）
    OLLAMA_BASE_URL: str = "http://localhost:11434/v1"
    OLLAMA_API_KEY: str = "ollama"  # Ollama不需要真实API key
    DEFAULT_MODEL: str = "qwen2.5:7b"  # Qwen 中文表现好，Ollama 本地免费
    
    # 应用配置
    APP_TITLE: str = "美食推荐助手"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "基于Ollama的智能美食推荐系统"
    
    # 聊天配置
    DEFAULT_TEMPERATURE: float = 0.7
    DEFAULT_MAX_TOKENS: int = 500
    MAX_HISTORY_LENGTH: int = 10  # 最大历史记录条数

    # 向量库 embedding：空=Chroma 默认；BAAI/bge-m3 或 BAAI/bge-small-zh-v1.5 中文效果更好，改后需重跑导入脚本
    EMBEDDING_MODEL: str = "BAAI/bge-small-zh-v1.5"
    # RAG 检索最低相似度，低于此值的结果不返回；设为 0 或负值表示不设阈值，按相似度排序返回
    RAG_MIN_SIMILARITY: float = -1
    # RAG 生成时温度，降低可提高「只用中文」等指令服从度（建议 0.3～0.5）
    RAG_TEMPERATURE: float = 0.4
    # 若模型仍回复英文，是否在返回前强制用模型再生成一遍中文（翻译/重说）
    RAG_FORCE_CHINESE_POSTPROCESS: bool = True
    
    @classmethod
    def get_ollama_config(cls) -> Dict[str, Any]:
        """获取Ollama配置"""
        return {
            "base_url": cls.OLLAMA_BASE_URL,
            "api_key": cls.OLLAMA_API_KEY,
            "default_model": cls.DEFAULT_MODEL
        }

settings = Settings()