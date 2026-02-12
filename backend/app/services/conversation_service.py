"""
多轮对话：不强调顺序，用 LLM 解析用户回复中「回答了哪几步、分别是什么」，
只问还没完成的步骤。三步：① 人数+几菜几汤 ② 忌口 ③ 偏好（可扩展，如川菜→重辣重油）。
"""
import asyncio
import logging
from typing import Dict, List, Any, Tuple, Optional

from ..models.conversation import (
    ConversationState,
    ConversationContext,
    ParsedUserIntent,
    get_step_completion,
)
from .vector_db_service import get_vector_db_service
from .rag_service import get_rag_service

logger = logging.getLogger(__name__)

# ============================================================================
# 常量定义
# ============================================================================

# 解析用户意图失败时的固定引导语（引导用户更具体地回答）
_INTENT_NOT_RECOGNIZED_MSG = (
    "没有识别到您的意思，请说得具体一点哦～"
)

# 会话存储
_sessions: Dict[str, Dict[str, Any]] = {}


# ============================================================================
# 辅助函数
# ============================================================================

def _suggest_dish_soup(people_count: int) -> str:
    """根据人数建议菜数和汤数"""
    if people_count <= 0:
        return "总有人要吃饭吧"
    return f"{people_count} ~ {people_count + 1}个菜就够啦, 可以再加个汤"

# ============================================================================
# 会话管理函数
# ============================================================================

def _get_session(session_id: str) -> Dict[str, Any]:
    """获取或创建会话；新会话为 INITIAL + 空上下文。"""
    if session_id not in _sessions:
        _sessions[session_id] = {
            "state": ConversationState.INITIAL,
            "context": ConversationContext().to_dict(),
            "last_system_question": None,  # 保存系统上次问的问题
        }
        logger.info("新建会话: session_id=%s", session_id)
    return _sessions[session_id]


def _save_session(session_id: str, state: ConversationState, context: ConversationContext, last_system_question: Optional[str] = None) -> None:
    """保存会话状态和上下文"""
    session = _sessions.get(session_id, {})
    _sessions[session_id] = {
        "state": state,
        "context": context.to_dict(),
        "last_system_question": last_system_question if last_system_question is not None else session.get("last_system_question"),
    }


# ============================================================================
# 意图解析和合并函数
# ============================================================================

def _merge_extracted(ctx: ConversationContext, extracted: ParsedUserIntent) -> None:
    """把 LLM 解析出的字段合并进上下文；只更新本次消息中提到的项。"""
    logger.info("extracted: %s", extracted)
    if not extracted:
        return
    
    # 人数
    if extracted.people_count is not None:
        try:
            ctx.people_count = int(extracted.people_count)
        except (TypeError, ValueError):
            pass
    # 仅当 LLM 明确标记「用户说了几菜几汤」时才更新数量，避免用户只说偏好/菜名时误改
    if extracted.update_dish_count and extracted.dish_count is not None:
        try:
            ctx.dish_count = int(extracted.dish_count)
        except (TypeError, ValueError):
            pass
    if extracted.update_soup_count and extracted.soup_count is not None:
        try:
            ctx.soup_count = int(extracted.soup_count)
        except (TypeError, ValueError):
            pass
    if extracted.no_avoid_foods:
        # 用户明确表示没有忌口
        logger.info("用户表示没有忌口")
        ctx.avoid_foods = []
        ctx.avoid_foods_answered = True
    elif extracted.avoid_foods:
        # 用户有具体忌口
        logger.info("extracted.avoid_foods: %s", extracted.avoid_foods)
        existing = set(ctx.avoid_foods or [])
        new_items = [item for item in extracted.avoid_foods if item != "无忌口"]
        ctx.avoid_foods = list(existing | set(new_items))
        ctx.avoid_foods_answered = True
    
    # 偏好处理
    if extracted.no_preferences:
        # 用户明确表示没有偏好
        logger.info("用户表示没有偏好")
        ctx.preferences = []
        ctx.preferences_answered = True
    elif extracted.preferences:
        # 用户有具体偏好
        existing = set(ctx.preferences or [])
        new_items = [item for item in extracted.preferences if item != "无偏好"]
        ctx.preferences = list(existing | set(new_items))
        ctx.preferences_answered = True


# ============================================================================
# 推荐生成相关函数
# ============================================================================

def _build_confirmation_suggestions(ctx: ConversationContext) -> List[Dict[str, Any]]:
    """根据当前上下文（偏好、几菜几汤、忌口）生成确认阶段的推荐列表，并写入 ctx.current_suggestions。"""
    vec = get_vector_db_service()
    rag = get_rag_service()
    preferences = ctx.preferences or []
    preference_analysis = rag.analyze_preferences(preferences)
    specific_dishes = preference_analysis.get("specific_dishes", [])
    vague_preferences = preference_analysis.get("vague_preferences", [])
    query_base = " ".join(vague_preferences) if vague_preferences else "家常菜"
    dish_n = ctx.dish_count or 3
    soup_n = ctx.soup_count or 0
    suggestions = vec.search_recipes_with_context(
        query=query_base,
        dish_n=dish_n,
        soup_n=soup_n,
        avoid_keywords=ctx.avoid_foods,
        specific_dishes=specific_dishes,
        vague_preferences=vague_preferences,
    )
    ctx.current_suggestions = suggestions
    return suggestions


def _format_confirmation_message(
    suggestions: List[Dict[str, Any]],
    header: str,
    dish_n: int,
    soup_n: int,
    footer: str = "没问题的话我来为您介绍这几道菜；想换菜或调整口味直接说～",
) -> str:
    """拼接确认阶段回复：标题 + 编号菜名列表 + 结尾引导。"""
    lines = [header]
    for i, r in enumerate(suggestions[: (dish_n + soup_n) or 5], 1):
        lines.append(f"{i}. {r.get('name', '未知')}")
    lines.append(footer)
    return "\n".join(lines)


def _ensure_full_recipe(r: Dict[str, Any], vec) -> Dict[str, Any]:
    """若菜谱缺 RAG 所需字段（如 ingredients/steps），则按 id 从向量库补全。"""
    need_fetch = not (r.get("ingredients") is not None and r.get("steps") is not None)
    if need_fetch and r.get("id"):
        full = vec.get_recipe_by_id(r["id"])
        if full:
            return full
    return r


async def _generate_final_recommendation(ctx: ConversationContext) -> Tuple[str, ConversationState, List[Dict[str, Any]]]:
    """最终推荐：已确认，直接用 context 里的 current_suggestions；缺完整数据时按 id 从向量库补全，再走 RAG 生成推荐语。"""
    recipes_raw = ctx.current_suggestions or []
    if not recipes_raw:
        return "暂未找到符合条件的菜谱，您可以放宽偏好或忌口再试～", ConversationState.FINAL_RECOMMENDATION, []

    vec = get_vector_db_service()
    recipes = [_ensure_full_recipe(r, vec) for r in recipes_raw]
    rag = get_rag_service()
    dish_n = max(1, ctx.dish_count or 3)
    soup_n = ctx.soup_count or 0
    avoid = ctx.avoid_foods or []

    user_context = "{}人，{}菜{}汤，忌口：{}，偏好：{}".format(
        ctx.people_count or 0,
        dish_n,
        soup_n,
        "、".join(avoid) if avoid else "无",
        "、".join(ctx.preferences or ["家常"]),
    )
    response = await rag.generate_recommendation_from_recipes(recipes, user_context)
    return response, ConversationState.FINAL_RECOMMENDATION, recipes


async def _ask_next_or_confirm(ctx: ConversationContext) -> Tuple[str, ConversationState, List[Dict[str, Any]]]:
    """根据三步完成情况，生成下一句问话或进入确认。"""
    completion = get_step_completion(ctx)
    step1, step2, step3 = completion["step1"], completion["step2"], completion["step3"]

    if not step1:
        if ctx.people_count is None:
            return "先了解一下～请问有几个人用餐？", ConversationState.INITIAL, []
        # 已有人数，问几菜几汤
        hint = _suggest_dish_soup(ctx.people_count or 2)
        return f"好的，{ctx.people_count} 人用餐。那您想要几个菜几个汤呢？（{hint}）", ConversationState.INITIAL, []

    if not step2:
        return "请问有什么忌口吗？比如不吃辣、不吃海鲜；没有就说「没有」。", ConversationState.INITIAL, []

    if not step3:
        return "今天有没有特别想吃的菜或菜系？比如川菜、清淡、下饭菜等。", ConversationState.INITIAL, []

    # 三步都齐了 → 生成初步推荐并进入确认
    suggestions = _build_confirmation_suggestions(ctx)
    dish_n = ctx.dish_count or 3
    soup_n = ctx.soup_count or 0
    response = _format_confirmation_message(suggestions, "根据您的需求，我初步推荐：", dish_n, soup_n)
    return response, ConversationState.CONFIRMATION, suggestions


# ============================================================================
# 状态处理函数
# ============================================================================

async def _handle_confirmation(session_id: str, message: str, ctx: ConversationContext) -> Tuple[str, ConversationState, List[Dict[str, Any]]]:
    """确认阶段：用户说可以 → 最终推荐；否则可再解析并更新后重新推荐。"""
    msg = (message or "").strip()
    if msg in ("可以", "就这些", "行", "好的", "没问题", "就这个"):
        return await _generate_final_recommendation(ctx)

    # 用户要调整：用 LLM 再解析一次，可能更新忌口/偏好，再查一轮
    # 获取系统上次问的问题（确认阶段的系统提问）
    session = _get_session(session_id)
    prev_system_question = session.get("last_system_question")
    rag = get_rag_service()
    extracted = await asyncio.to_thread(rag.parse_user_answers, message, ctx.to_dict(), prev_system_question)
    _merge_extracted(ctx, extracted)

    suggestions = _build_confirmation_suggestions(ctx)
    dish_n = ctx.dish_count or 3
    soup_n = ctx.soup_count or 0
    response = _format_confirmation_message(
        suggestions,
        "已按您的意思调整，当前推荐：",
        dish_n,
        soup_n,
        footer="没问题的话我来为您介绍这几道菜；还想调整直接说～",
    )
    return response, ConversationState.CONFIRMATION, suggestions


async def _handle_final(session_id: str, message: str, ctx: ConversationContext) -> Tuple[str, ConversationState, List[Dict[str, Any]]]:
    """推荐完成后"""
    return "还想再配一桌菜可以说「再推荐一桌」；问某道菜的做法也可以直接说菜名～", ConversationState.FINAL_RECOMMENDATION, []


# ============================================================================
# 主入口函数
# ============================================================================

async def process_message(session_id: str, message: str) -> Dict[str, Any]:
    """
    处理用户一条消息：用 LLM 解析本条消息中回答了哪些步骤、分别是什么，
    合并进上下文，再根据三步完成情况决定下一句（只问未完成的）或进入确认/最终推荐。
    
    Args:
        session_id: 会话ID
        message: 用户消息
        
    Returns:
        包含响应、状态、上下文、步骤完成情况等的字典
    """
    # 1. 获取或创建会话
    session = _get_session(session_id)
    state = session["state"]
    ctx = ConversationContext.from_dict(session["context"])

    # 2. 检查是否重新开始
    if "再推荐" in (message or "") or "重新" in (message or "") or "再来" in (message or ""):
        state = ConversationState.INITIAL
        ctx = ConversationContext()

    # 3. 根据当前状态处理消息
    last_system_question = None  # 本次系统回复，用于下次解析用户回答
    suggestions = []  # 当前推荐的菜谱列表
    if state == ConversationState.CONFIRMATION:
        response, next_state, suggestions = await _handle_confirmation(session_id, message, ctx)
        last_system_question = response
    elif state == ConversationState.FINAL_RECOMMENDATION:
        response, next_state, suggestions = await _handle_final(session_id, message, ctx)
        last_system_question = response
    else:
        # INITIAL：LLM 解析用户消息并合并；解析失败时返回固定引导语，不合并、不推进
        rag = get_rag_service()
        prev_system_question = session.get("last_system_question")
        if prev_system_question:
            logger.debug("使用系统提问上下文解析用户回答: %s", prev_system_question[:100] if len(prev_system_question) > 100 else prev_system_question)
        try:
            extracted = await asyncio.to_thread(rag.parse_user_answers, message, ctx.to_dict(), prev_system_question)
        except Exception as e:
            logger.warning("LLM 解析用户意图失败: %s", e)
            extracted = None
        if extracted is None:
            # 引导语 + 再问一次（若有上次提问则附上）
            response = _INTENT_NOT_RECOGNIZED_MSG
            if prev_system_question and str(prev_system_question).strip():
                response = response + "\n" + prev_system_question.strip()
            suggestions = []
        else:
            logger.debug("合并用户意图: %s", extracted)
            _merge_extracted(ctx, extracted)
            response, next_state, suggestions = await _ask_next_or_confirm(ctx)
        last_system_question = response

    # 4. 保存会话状态（包括系统提问）
    _save_session(session_id, next_state, ctx, last_system_question)

    # 5. 构建返回结果
    step_completion = get_step_completion(ctx)
    done_count = sum(1 for v in step_completion.values() if v)
    # 从 context 中获取 suggestions，如果没有则使用函数返回的
    final_suggestions = ctx.current_suggestions if ctx.current_suggestions else suggestions

    return {
        "response": response,
        "next_state": next_state.value,
        "context": ctx.to_dict(),
        "step_completion": step_completion,
        "suggestions": final_suggestions,
        "step": done_count,
        "total_steps": 3,
    }
