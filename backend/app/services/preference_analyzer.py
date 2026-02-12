"""
偏好分析：将用户偏好列表拆分为「具体菜名」与「模糊偏好」，供检索与规划使用。
"""
import logging
from typing import List, Dict, Any, Optional

from .llm_utils import extract_json_from_response
from ..core.prompts import PREFERENCE_ANALYZER

logger = logging.getLogger(__name__)


class PreferenceAnalyzer:
    """
    用 LLM 将用户偏好拆分为 specific_dishes 与 vague_preferences。
    与 PreferenceEnhancer 配合：先分析再增强模糊偏好。
    """

    def __init__(self, ollama_client: Any) -> None:
        self.llm = ollama_client

    def analyze(self, preferences: List[str]) -> Dict[str, List[str]]:
        """
        分析用户偏好，分离具体菜名和模糊偏好。

        Args:
            preferences: 用户偏好列表，如 ["西红柿炒鸡蛋", "川菜", "清淡"]

        Returns:
            包含 specific_dishes 和 vague_preferences 的字典
        """
        if not preferences:
            return {"specific_dishes": [], "vague_preferences": []}

        try:
            prefs_text = "、".join(preferences)
            prompt = PREFERENCE_ANALYZER.format(prefs_text=prefs_text)
            resp = self.llm.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300,
            )
            content = (resp.choices[0].message.content or "").strip()
            result = extract_json_from_response(content)
            if not result:
                logger.warning("偏好分析未解析到 JSON，回退为全部模糊偏好")
                return {"specific_dishes": [], "vague_preferences": preferences}

            specific_dishes = result.get("specific_dishes", []) or []
            vague_preferences = result.get("vague_preferences", []) or []
            logger.info("偏好分析结果: 具体菜名=%s, 模糊偏好=%s", specific_dishes, vague_preferences)
            return {
                "specific_dishes": specific_dishes if isinstance(specific_dishes, list) else [],
                "vague_preferences": vague_preferences if isinstance(vague_preferences, list) else [],
            }
        except Exception as e:
            logger.error("偏好分析失败: %s", e)
            return {"specific_dishes": [], "vague_preferences": preferences}


_preference_analyzer: Optional["PreferenceAnalyzer"] = None


def get_preference_analyzer() -> PreferenceAnalyzer:
    """获取偏好分析器单例（复用 RAG 的 ollama_client）。"""
    global _preference_analyzer
    if _preference_analyzer is None:
        from .rag_service import get_rag_service
        _preference_analyzer = PreferenceAnalyzer(get_rag_service().ollama_client)
    return _preference_analyzer
