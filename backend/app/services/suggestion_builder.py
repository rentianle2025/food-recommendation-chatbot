"""
推荐候选构建：偏好分析 → 偏好增强 → 向量检索 → LLM 套餐规划。
将「确认阶段」的推荐流水线从 conversation_service 抽离，保持对话层只做状态与流程控制。
"""
import asyncio
from typing import List, Dict, Any

from ..models.conversation import ConversationContext
from ..core.messages import LABEL_NONE, DEFAULT_PREFERENCE, FOOTER_CONFIRM_DEFAULT, RECIPE_NAME_UNKNOWN
from .vector_db_service import get_vector_db_service
from .rag_service import get_rag_service
from .preference_enhancer import get_preference_enhancer
from .preference_analyzer import get_preference_analyzer


async def build_confirmation_suggestions(ctx: ConversationContext) -> List[Dict[str, Any]]:
    """
    阶段0 偏好增强（不写 context）→ 阶段1 检索 → 阶段2/3 LLM 规划套餐。
    写入 ctx.current_suggestions 并返回；无候选时清空并返回 []。
    """
    vec = get_vector_db_service()
    rag = get_rag_service()
    analyzer = get_preference_analyzer()
    preferences = ctx.preferences or []
    preference_analysis = analyzer.analyze(preferences)
    specific_dishes = list(preference_analysis.get("specific_dishes", []) or [])
    vague_preferences = list(preference_analysis.get("vague_preferences", []) or [])
    avoid_foods = ctx.avoid_foods or []

    enhancer = get_preference_enhancer()
    enhanced = vague_preferences and await asyncio.to_thread(enhancer.enhance, vague_preferences) or {}
    if enhanced:
        specific_dishes = (specific_dishes + (enhanced.get("typical_dishes") or [])[:5])[:10]
        extra = (enhanced.get("features") or [])[:3] + (enhanced.get("related_queries") or [])[:2]
        vague_preferences = (vague_preferences + extra)[:12]
        avoid_foods = (avoid_foods + (enhanced.get("avoid") or [])[:5])[:10]

    query_base = " ".join(vague_preferences) if vague_preferences else "家常菜"
    dish_n = ctx.dish_count or 3
    soup_n = ctx.soup_count or 0
    candidates_by_category = vec.search_recipes_with_context(
        query=query_base,
        dish_n=dish_n,
        soup_n=soup_n,
        avoid_keywords=avoid_foods,
        specific_dishes=specific_dishes,
        vague_preferences=vague_preferences,
    )
    meat = candidates_by_category.get("dishes_meat") or []
    veg = candidates_by_category.get("dishes_veg") or []
    soups = candidates_by_category.get("soups") or []
    if not meat and not veg and not soups:
        ctx.current_suggestions = []
        return []

    user_context = "{}人，{}菜{}汤，忌口：{}，偏好：{}".format(
        ctx.people_count or 0,
        dish_n,
        soup_n,
        "、".join(ctx.avoid_foods or []) if ctx.avoid_foods else LABEL_NONE,
        "、".join(ctx.preferences or [DEFAULT_PREFERENCE]),
    )
    suggestions = await rag.plan_meal_from_candidates(
        candidates_by_category,
        dish_n,
        soup_n,
        user_context,
        preference_hint=vague_preferences,
        avoid_hint=avoid_foods,
    )
    ctx.current_suggestions = suggestions
    return suggestions


def format_confirmation_message(
    suggestions: List[Dict[str, Any]],
    header: str,
    dish_n: int,
    soup_n: int,
    footer: str = FOOTER_CONFIRM_DEFAULT,
) -> str:
    """拼接确认阶段回复：标题 + 编号菜名列表 + 结尾引导。"""
    lines = [header]
    for i, r in enumerate(suggestions[: (dish_n + soup_n) or 5], 1):
        lines.append(f"{i}. {r.get('name', RECIPE_NAME_UNKNOWN)}")
    lines.append(footer)
    return "\n".join(lines)


def ensure_full_recipe(r: Dict[str, Any], vec: Any) -> Dict[str, Any]:
    """若菜谱缺 RAG 所需字段（如 ingredients/steps），则按 id 从向量库补全。"""
    need_fetch = not (r.get("ingredients") is not None and r.get("steps") is not None)
    if need_fetch and r.get("id"):
        full = vec.get_recipe_by_id(r["id"])
        if full:
            return full
    return r
