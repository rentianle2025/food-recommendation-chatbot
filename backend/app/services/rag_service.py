"""
RAG 服务：LLM 解析用户意图、套餐搭配规划、根据菜谱列表生成推荐语。
检索由 conversation_service 调用 vector_db 完成，本模块做规划与生成。
"""
import asyncio
import json
import logging
from typing import List, Dict, Optional, Any, Union

from .ollama_client import OllamaClient
from .llm_utils import extract_json_from_response
from ..core.config import settings
from ..core.prompts import (
    PARSE_USER_ANSWERS,
    PLAN_MEAL_FROM_CANDIDATES,
    PLAN_MEAL_BY_CATEGORY,
    GENERATE_RECOMMENDATION_SYSTEM,
    PARSE_RECIPE_QUERY,
)
from ..core.messages import (
    CATEGORY_SOUP,
    DEFAULT_PREFERENCE,
    LABEL_NONE,
    NO_RECIPES_FOUND,
    LLM_GENERATION_ERROR,
    RECIPE_NAME_UNKNOWN,
    RECIPE_DESC_NONE,
    RECIPE_STEPS_NONE,
    RECIPE_INGREDIENTS_NONE,
)
from ..models.conversation import ParsedUserIntent

logger = logging.getLogger(__name__)


class RAGService:
    """RAG 服务：用户意图解析 + 根据已选菜谱生成推荐语。"""

    def __init__(self) -> None:
        self.ollama_client = OllamaClient()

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
            logger.error("LLM生成失败: %s", e)
            return LLM_GENERATION_ERROR

    def _build_recommendation_context(self, recipes: List[Dict]) -> str:
        """用菜谱列表（name/description/ingredients/steps）构建给 LLM 的上下文文本。"""
        context_parts = []
        for i, r in enumerate(recipes, 1):
            name = r.get("name") or RECIPE_NAME_UNKNOWN
            desc = r.get("description") or RECIPE_DESC_NONE
            ing_list = r.get("ingredients") or []
            ing_texts = []
            for it in ing_list[:20]:
                if isinstance(it, dict):
                    ing_texts.append(it.get("text_quantity") or it.get("name") or "")
                else:
                    ing_texts.append(str(it))
            ing_str = "；".join([t for t in ing_texts if str(t).strip()]) or RECIPE_INGREDIENTS_NONE
            st_list = r.get("steps") or []
            steps_preview = []
            for st in st_list[:12]:
                if isinstance(st, dict):
                    steps_preview.append(st.get("description") or "")
                else:
                    steps_preview.append(str(st))
            steps_str = "\n".join([t for t in steps_preview if str(t).strip()]) or RECIPE_STEPS_NONE
            if len(steps_str) > 400:
                steps_str = steps_str[:400] + "..."
            context_parts.append(
                f"{i}. {name}\n   描述: {desc}\n   食材: {ing_str}\n   步骤: {steps_str}\n"
            )
        return "\n".join(context_parts) if context_parts else LABEL_NONE

    def _format_candidate_lines(self, items: List[Dict]) -> str:
        """将候选列表格式化为「序号. id=xxx 名称=xxx 描述=xxx」多行文本。"""
        lines = []
        for i, r in enumerate(items, 1):
            rid = r.get("id") or ""
            name = (r.get("name") or RECIPE_NAME_UNKNOWN).strip()
            desc = (r.get("description") or "").strip()
            if len(desc) > 80:
                desc = desc[:80].rstrip() + "…"
            lines.append(f"{i}. id={rid} 名称={name} 描述={desc}")
        return "\n".join(lines) if lines else "无"

    def _plan_meal_from_candidates_sync(
        self,
        candidates: Union[List[Dict], Dict[str, List[Dict]]],
        dish_n: int,
        soup_n: int,
        user_context: str,
        preference_hint: Optional[List[str]] = None,
        avoid_hint: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        阶段3：从候选中由 LLM 规划套餐。candidates 可为「荤/素/汤」三分列表（dict），
        则按类型均衡选；或为单一列表（list）则走原逻辑。
        """
        total_want = dish_n + soup_n
        if total_want <= 0:
            return []

        # 按「荤/素/汤」三分结构处理
        if isinstance(candidates, dict):
            meat = candidates.get("dishes_meat") or []
            veg = candidates.get("dishes_veg") or []
            soups = candidates.get("soups") or []
            if not meat and not veg and not soups:
                return []
            id_to_recipe = {r.get("id"): r for r in meat + veg + soups if r.get("id")}
            prefs_str = "、".join(preference_hint) if preference_hint else LABEL_NONE
            avoid_str = "、".join(avoid_hint) if avoid_hint else LABEL_NONE
            prompt = PLAN_MEAL_BY_CATEGORY.format(
                dish_n=dish_n,
                soup_n=soup_n,
                total_want=total_want,
                user_context=user_context,
                prefs_str=prefs_str,
                avoid_str=avoid_str,
                meat_candidates_text=self._format_candidate_lines(meat),
                veg_candidates_text=self._format_candidate_lines(veg),
                soup_candidates_text=self._format_candidate_lines(soups),
            )
            try:
                resp = self.ollama_client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=400,
                )
                content = (resp.choices[0].message.content or "").strip()
                data = extract_json_from_response(content)
                ids = (data.get("selected_ids") or []) if data else []
                if isinstance(ids, list):
                    seen = set()
                    ordered = []
                    for rid in ids:
                        if rid in id_to_recipe and rid not in seen:
                            seen.add(rid)
                            ordered.append(id_to_recipe[rid])
                    if len(ordered) >= total_want:
                        return ordered[:total_want]
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                logger.warning("LLM 套餐规划 JSON 解析失败，使用荤素均衡回退: %s", e)
            # 回退：荤素均衡取菜，再取汤
            ordered = []
            need_meat = (dish_n + 1) // 2
            need_veg = dish_n - need_meat
            for r in meat[:need_meat]:
                ordered.append(r)
            for r in veg[:need_veg]:
                ordered.append(r)
            if len(ordered) < dish_n:
                for r in meat[need_meat:] + veg[need_veg:]:
                    if len(ordered) >= dish_n:
                        break
                    if r.get("id") and r not in ordered:
                        ordered.append(r)
            ordered = ordered[:dish_n]
            for r in soups[:soup_n]:
                ordered.append(r)
            return ordered[:total_want]

        # 原逻辑：单一列表
        if not candidates or not isinstance(candidates, list):
            return []
        id_to_recipe = {r.get("id"): r for r in candidates if r.get("id")}
        lines = []
        for i, r in enumerate(candidates):
            rid = r.get("id") or ""
            name = (r.get("name") or RECIPE_NAME_UNKNOWN).strip()
            cat = (r.get("category") or "").strip()
            desc = (r.get("description") or "").strip()
            if len(desc) > 80:
                desc = desc[:80].rstrip() + "…"
            lines.append(f"{i}. id={rid} 名称={name} 分类={cat} 描述={desc}")
        candidates_text = "\n".join(lines)
        prefs_str = "、".join(preference_hint) if preference_hint else LABEL_NONE
        avoid_str = "、".join(avoid_hint) if avoid_hint else LABEL_NONE
        prompt = PLAN_MEAL_FROM_CANDIDATES.format(
            dish_n=dish_n,
            soup_n=soup_n,
            category_soup=CATEGORY_SOUP,
            total_want=total_want,
            user_context=user_context,
            prefs_str=prefs_str,
            avoid_str=avoid_str,
            candidates_text=candidates_text,
        )
        try:
            resp = self.ollama_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=400,
            )
            content = (resp.choices[0].message.content or "").strip()
            data = extract_json_from_response(content)
            ids = (data.get("selected_ids") or []) if data else []
            if isinstance(ids, list):
                seen_ids = set()
                ordered = []
                for rid in ids:
                    if rid in id_to_recipe and rid not in seen_ids:
                        seen_ids.add(rid)
                        ordered.append(id_to_recipe[rid])
                if len(ordered) >= total_want:
                    return ordered[:total_want]
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.warning("LLM 套餐规划 JSON 解析失败，使用候选顺序回退: %s", e)
        dishes = [r for r in candidates if (r.get("category") or "").strip() != CATEGORY_SOUP][:dish_n]
        soups = [r for r in candidates if (r.get("category") or "").strip() == CATEGORY_SOUP][:soup_n]
        return dishes + soups

    async def plan_meal_from_candidates(
        self,
        candidates: Union[List[Dict], Dict[str, List[Dict]]],
        dish_n: int,
        soup_n: int,
        user_context: str,
        preference_hint: Optional[List[str]] = None,
        avoid_hint: Optional[List[str]] = None,
    ) -> List[Dict]:
        """从候选中由 LLM 规划套餐。candidates 可为荤/素/汤三分 dict，则强制分类型均衡选。"""
        return await asyncio.to_thread(
            self._plan_meal_from_candidates_sync,
            candidates,
            dish_n,
            soup_n,
            user_context,
            preference_hint,
            avoid_hint,
        )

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
            return NO_RECIPES_FOUND
        context_text = self._build_recommendation_context(recipes)
        rag_temp = temperature if temperature is not None else getattr(settings, "RAG_TEMPERATURE", 0.4)
        enhanced_prompt = GENERATE_RECOMMENDATION_SYSTEM.format(
            context=context_text,
            user_context=user_context,
            dish_count=len(recipes),
        )
        return await self._generate_with_llm(
            user_query=user_context,
            enhanced_prompt=enhanced_prompt,
            context=None,
            temperature=rag_temp,
            max_tokens=max_tokens,
        )

    def parse_user_answers(self, user_message: str, context_dict: Dict[str, Any], system_question: Optional[str] = None) -> ParsedUserIntent:
        """
        用 LLM 从用户消息中解析：人数、几菜几汤、忌口、偏好。
        只返回本条消息中明确提到的字段；偏好可适当扩充（如川菜→重辣、重油）。
        
        Args:
            user_message: 用户消息
            context_dict: 当前对话上下文
            system_question: 系统刚才问的问题（可选），用于帮助 LLM 理解用户回答的上下文
        """
        try:
            suggestions = context_dict.get("current_suggestions") or []
            current_suggestions_summary = "\n".join(
                f"{i}. {r.get('name') or '未知'}" for i, r in enumerate(suggestions, 1)
            ) if suggestions else "无"
            logger.debug("使用系统提问上下文: %s", system_question[:100] if len(system_question or "") > 100 else system_question)
            prompt = PARSE_USER_ANSWERS.format(
                system_question=system_question or LABEL_NONE,
                user_message=user_message,
                current_suggestions_summary=current_suggestions_summary,
            )

            resp = self.ollama_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=400,
            )
            content = (resp.choices[0].message.content or "").strip()
            raw_dict = extract_json_from_response(content)
            if not raw_dict:
                logger.warning("LLM 未返回有效 JSON，用户消息=%r", user_message)
                return ParsedUserIntent()
            logger.info("LLM 解析用户意图: 用户消息=%r -> %s", user_message, json.dumps(raw_dict, ensure_ascii=False))
            return ParsedUserIntent.from_dict(raw_dict)
            
        except Exception as e:
            err_msg = str(e)
            if "502" in err_msg or "Bad Gateway" in err_msg:
                logger.error("解析用户意图失败: Ollama 服务返回 502，请检查：1) ollama serve 是否运行 2) 模型是否已加载（ollama pull %s）", getattr(self.ollama_client, 'model', 'unknown'))
            else:
                logger.error("解析用户意图失败: %s", err_msg)
            return ParsedUserIntent()

    def parse_recipe_query(self, user_message: str, suggestions: List[Dict]) -> Optional[int]:
        """
        解析用户是否在问某道菜的详细做法；若是则返回该菜的序号（1-based）。
        suggestions 为当前推荐列表，顺序即上桌顺序。
        """
        if not user_message or not suggestions:
            return None
        dish_list = "\n".join(f"{i}. {r.get('name') or '未知'}" for i, r in enumerate(suggestions, 1))
        total = len(suggestions)
        prompt = PARSE_RECIPE_QUERY.format(
            dish_list=dish_list,
            user_message=user_message.strip(),
            total=total,
        )
        try:
            resp = self.ollama_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=80,
            )
            content = (resp.choices[0].message.content or "").strip()
            data = extract_json_from_response(content)
            if not data or not data.get("asking_recipe"):
                return None
            idx = data.get("dish_index")
            if isinstance(idx, int) and 1 <= idx <= total:
                return idx
            return None
        except Exception as e:
            logger.warning("解析问做法意图失败: %s", e)
            return None

    def format_recipe_detail(self, recipe: Dict) -> str:
        """将单道菜谱格式化为详细做法文案（食材 + 步骤）。"""
        name = recipe.get("name") or RECIPE_NAME_UNKNOWN
        desc = recipe.get("description") or RECIPE_DESC_NONE
        ing_list = recipe.get("ingredients") or []
        ing_texts = []
        for it in ing_list[:30]:
            if isinstance(it, dict):
                ing_texts.append(it.get("text_quantity") or it.get("name") or "")
            else:
                ing_texts.append(str(it))
        ing_str = "；".join([t for t in ing_texts if str(t).strip()]) or RECIPE_INGREDIENTS_NONE
        st_list = recipe.get("steps") or []
        steps_lines = []
        for i, st in enumerate(st_list[:30], 1):
            if isinstance(st, dict):
                steps_lines.append(f"{i}. {st.get('description') or ''}")
            else:
                steps_lines.append(f"{i}. {st}")
        steps_str = "\n".join(steps_lines) if steps_lines else RECIPE_STEPS_NONE
        return f"【{name}】\n描述：{desc}\n\n食材：{ing_str}\n\n步骤：\n{steps_str}"

rag_service = RAGService()


def get_rag_service() -> RAGService:
    """获取 RAG 服务单例。"""
    return rag_service
