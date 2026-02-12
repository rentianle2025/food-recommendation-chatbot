"""
查询/偏好增强：用 LLM 的世界知识扩展用户偏好，仅用于检索与筛选，不写入 context。
"""
import logging
from typing import List, Dict, Any, Optional

from .llm_utils import extract_json_from_response
from ..core.prompts import PREFERENCE_ENHANCER

logger = logging.getLogger(__name__)


class PreferenceEnhancer:
    """
    偏好增强引擎：将模糊偏好扩展为典型菜品、特征、食材等，便于向量检索与后续筛选。
    不修改 context，仅在本轮检索时使用。
    """

    def __init__(self, ollama_client: Any) -> None:
        self.llm = ollama_client

    def enhance(self, preferences: List[str]) -> Dict[str, List[str]]:
        """
        将用户偏好扩展为结构化检索条件。
        返回 typical_dishes, features, ingredients, avoid, related_queries，均为字符串列表。
        """
        if not preferences:
            return self._empty()
        query = "、".join(p for p in preferences if p and str(p).strip())
        if not query:
            return self._empty()
        try:
            expanded = self._expand_intent(query)
            return self._normalize(expanded)
        except Exception as e:
            logger.warning("偏好增强失败，使用空扩展: %s", e)
            return self._empty()

    def _empty(self) -> Dict[str, List[str]]:
        return {
            "typical_dishes": [],
            "features": [],
            "ingredients": [],
            "avoid": [],
            "related_queries": [],
        }

    def _normalize(self, raw: Dict[str, Any]) -> Dict[str, List[str]]:
        def to_list(x: Any) -> List[str]:
            if not x:
                return []
            if isinstance(x, list):
                return [str(i).strip() for i in x if str(i).strip()][:15]
            return [str(x).strip()] if str(x).strip() else []

        return {
            "typical_dishes": to_list(raw.get("typical_dishes")),
            "features": to_list(raw.get("features")),
            "ingredients": to_list(raw.get("ingredients")),
            "avoid": to_list(raw.get("avoid")),
            "related_queries": to_list(raw.get("related_queries")),
        }

    def _expand_intent(self, query: str) -> Dict[str, Any]:
        prompt = PREFERENCE_ENHANCER.format(query=query)
        resp = self.llm.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=400,
        )
        content = (resp.choices[0].message.content or "").strip()
        result = extract_json_from_response(content)
        if result:
            logger.info("content: %s", result)
            return result
        logger.warning("偏好增强未解析到 JSON")
        return self._empty()


_preference_enhancer: Optional[PreferenceEnhancer] = None


def get_preference_enhancer() -> PreferenceEnhancer:
    """获取偏好增强器单例（复用 RAG 的 ollama_client）。"""
    global _preference_enhancer
    if _preference_enhancer is None:
        from .rag_service import get_rag_service
        _preference_enhancer = PreferenceEnhancer(get_rag_service().ollama_client)
    return _preference_enhancer
