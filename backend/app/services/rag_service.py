"""
RAG 服务：LLM 解析用户意图（人数/几菜几汤/忌口/偏好）、根据菜谱列表生成推荐语。
检索由 conversation_service 调用 vector_db 完成，本模块只做生成与解析。
"""
import json
import logging
import re
from typing import List, Dict, Optional, Any

from .ollama_client import OllamaClient
from .vector_db_service import get_vector_db_service
from ..core.config import settings

logger = logging.getLogger(__name__)


class RAGService:
    """RAG 服务：用户意图解析 + 根据已选菜谱生成推荐语。"""

    def __init__(self) -> None:
        self.ollama_client = OllamaClient()
        self.vector_db_service = get_vector_db_service()

    async def _generate_with_llm(
        self,
        user_query: str,
        enhanced_prompt: str,
        context: Optional[List[Dict]],
        temperature: float,
        max_tokens: int
    ) -> str:
        """
        使用LLM生成回复
        
        Args:
            user_query: 用户查询
            enhanced_prompt: 增强提示
            context: 对话上下文
            temperature: 温度参数
            max_tokens: 最大生成长度
            
        Returns:
            生成的回复
        """
        try:
            # 构建消息
            messages = [
                {
                    "role": "system",
                    "content": enhanced_prompt
                },
                {
                    "role": "user",
                    "content": user_query
                }
            ]
            
            # 添加上下文
            if context:
                messages[1:1] = context
            
            # 调用LLM
            response = self.ollama_client.chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False
            )
            
            # 获取回复
            assistant_reply = response.choices[0].message.content
            return assistant_reply
            
        except Exception as e:
            logger.error(f"LLM生成失败: {str(e)}")
            return "抱歉，生成回复时出现了问题。请重试。"

    def _build_recommendation_context(self, recipes: List[Dict]) -> str:
        """用菜谱列表（name/description/ingredients/steps）构建给 LLM 的上下文文本。"""
        context_parts = []
        for i, r in enumerate(recipes, 1):
            name = r.get("name") or "未知"
            desc = r.get("description") or "无"
            ing_list = r.get("ingredients") or []
            ing_texts = []
            for it in ing_list[:20]:
                if isinstance(it, dict):
                    ing_texts.append(it.get("text_quantity") or it.get("name") or "")
                else:
                    ing_texts.append(str(it))
            ing_str = "；".join([t for t in ing_texts if str(t).strip()]) or "无"
            st_list = r.get("steps") or []
            steps_preview = []
            for st in st_list[:12]:
                if isinstance(st, dict):
                    steps_preview.append(st.get("description") or "")
                else:
                    steps_preview.append(str(st))
            steps_str = "\n".join([t for t in steps_preview if str(t).strip()]) or "无"
            if len(steps_str) > 400:
                steps_str = steps_str[:400] + "..."
            context_parts.append(
                f"{i}. {name}\n   描述: {desc}\n   食材: {ing_str}\n   步骤: {steps_str}\n"
            )
        return "\n".join(context_parts) if context_parts else "无"

    async def generate_recommendation_from_recipes(
        self,
        recipes: List[Dict],
        user_context: str,
        temperature: float = None,
        max_tokens: int = 800,
    ) -> str:
        """
        根据已检索到的菜谱列表 + 用户需求描述，用 LLM 生成推荐语（走 RAG 的「先检索再问 LLM」）。
        recipes: 来自向量检索的菜谱列表（含 name, description, ingredients, steps 等）
        user_context: 用户需求摘要，如「3人，3菜1汤，忌口：辣，偏好：川菜」
        """
        if not recipes:
            return "暂未找到符合条件的菜谱，您可以放宽偏好或忌口再试～"
        context_text = self._build_recommendation_context(recipes)
        rag_temp = temperature if temperature is not None else getattr(settings, "RAG_TEMPERATURE", 0.4)
        system_template = """你是一位专业的美食顾问。你必须且仅使用简体中文回复。
规则：菜名、食材、步骤、描述全部用中文；禁止出现英文词；禁止用英文句子。

【已选菜谱信息】
{context}

【用户需求】
{user_context}

请根据上述菜谱和用户需求，用一段话写出推荐语：先简要概括本桌搭配（几人几菜几汤、口味），再按顺序列出每道菜/汤的名称并一句话说明特点。结尾可加一句「需要某道菜的详细做法可以问我」。不要编造菜谱中没有的内容。"""
        enhanced_prompt = system_template.format(
            context=context_text,
            user_context=user_context,
        )
        return await self._generate_with_llm(
            user_query=user_context,
            enhanced_prompt=enhanced_prompt,
            context=None,
            temperature=rag_temp,
            max_tokens=max_tokens,
        )

    def parse_user_answers(self, user_message: str, context_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        用 LLM 从用户消息中解析：人数、几菜几汤、忌口、偏好。
        只返回本条消息中明确提到的字段；偏好可适当扩充（如川菜→重辣、重油）。
        """
        try:
            ctx_str = json.dumps(context_dict, ensure_ascii=False)
            prompt = f"""从用户消息中提取以下信息，只输出用户在本条消息中明确提到的字段的 JSON，不要编造。
字段说明：
- people_count: 用餐人数，整数
- dish_count: 菜的数量，整数
- soup_count: 汤的数量，整数（没有汤则为 0）
- avoid_foods: 忌口列表；用户说「没有」「无忌口」时输出空数组 []
- preferences: 口味/菜系偏好列表，可适当扩充（如川菜→川菜、重辣、重油）

只输出一个 JSON 对象，不要其他文字。未提到的字段不要出现在 JSON 里。

用户消息：{user_message}

当前已知：{ctx_str}
"""
            resp = self.ollama_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=400,
            )
            content = (resp.choices[0].message.content or "").strip()
            if "```" in content:
                content = re.sub(r"```(?:json)?\s*", "", content).replace("```", "").strip()
            start = content.find("{")
            if start >= 0:
                end = content.rfind("}")
                if end > start:
                    content = content[start : end + 1]
            out = json.loads(content)
            logger.info("LLM 解析用户意图: 用户消息=%r -> %s", user_message, json.dumps(out, ensure_ascii=False))
            return out
        except json.JSONDecodeError as e:
            logger.warning("LLM 返回的 JSON 解析失败: %s，原始内容: %r", e, content[:200] if 'content' in locals() else 'N/A')
            return {}
        except Exception as e:
            err_msg = str(e)
            if "502" in err_msg or "Bad Gateway" in err_msg:
                logger.error("解析用户意图失败: Ollama 服务返回 502，请检查：1) ollama serve 是否运行 2) 模型是否已加载（ollama pull %s）", getattr(self.ollama_client, 'model', 'unknown'))
            else:
                logger.error("解析用户意图失败: %s", err_msg)
            return {}

rag_service = RAGService()


def get_rag_service() -> RAGService:
    """获取 RAG 服务单例。"""
    return rag_service
