"""
多轮对话（状态机）接口
"""
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from ..models.schemas import ErrorResponse
from ..services.conversation_service import process_message

router = APIRouter(prefix="/api/conversation", tags=["conversation"])
logger = logging.getLogger(__name__)


class ConversationRequest(BaseModel):
    """对话请求"""
    session_id: Optional[str] = None
    message: str


@router.post("", response_model=dict)
async def conversation_api(req: ConversationRequest):
    """
    多轮推荐对话：按状态机收集人数、菜汤数、忌口、偏好，最后给出推荐。

    - session_id: 可选，不传则用默认会话（单会话模式）
    - message: 用户当前消息

    返回：response, next_state, context, suggestions, step, total_steps
    """
    try:
        session_id = (req.session_id or "").strip() or "default"
        result = await process_message(session_id, (req.message or "").strip())
        return result
    except Exception as e:
        logger.exception("对话处理失败: %s", e)
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                detail="对话处理失败，请稍后重试",
                error_type="conversation_error",
                suggestion="请重试或刷新页面",
            ).model_dump(),
        )
