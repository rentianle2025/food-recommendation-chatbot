"""
对话状态机模型：多轮推荐流程的状态与上下文
"""
from enum import Enum
from typing import List, Optional, Any, Dict


class ConversationState(str, Enum):
    """对话状态：收集阶段 → 确认 → 最终推荐"""
    INITIAL = "INITIAL"
    CONFIRMATION = "CONFIRMATION"
    FINAL_RECOMMENDATION = "FINAL_RECOMMENDATION"


# 三步收集：1=人数+几菜几汤 2=忌口 3=偏好（可扩展）
def get_step_completion(ctx: "ConversationContext") -> Dict[str, bool]:
    """返回三步完成情况，供前端展示"""
    step1 = ctx.people_count is not None and ctx.dish_count is not None
    step2 = getattr(ctx, "avoid_answered", False)
    step3 = getattr(ctx, "preferences_answered", False)
    return {"step1": step1, "step2": step2, "step3": step3}


class ConversationContext:
    """单次会话的上下文；三步：人数+几菜几汤、忌口、偏好"""
    __slots__ = (
        "people_count",
        "dish_count",
        "soup_count",
        "avoid_foods",
        "avoid_answered",
        "preferences",
        "preferences_answered",
        "cuisine",
        "cooking_style",
        "current_suggestions",
    )

    def __init__(
        self,
        people_count: Optional[int] = None,
        dish_count: Optional[int] = None,
        soup_count: Optional[int] = None,
        avoid_foods: Optional[List[str]] = None,
        avoid_answered: bool = False,
        preferences: Optional[List[str]] = None,
        preferences_answered: bool = False,
        cuisine: Optional[str] = None,
        cooking_style: Optional[str] = None,
        current_suggestions: Optional[List[Dict[str, Any]]] = None,
    ):
        self.people_count = people_count
        self.dish_count = dish_count
        self.soup_count = soup_count if soup_count is not None else 0
        # 使用 set 去重
        self.avoid_foods = list(set(avoid_foods)) if avoid_foods else []
        self.avoid_answered = avoid_answered
        # 使用 set 去重
        self.preferences = list(set(preferences)) if preferences else []
        self.preferences_answered = preferences_answered
        self.cuisine = cuisine
        self.cooking_style = cooking_style
        self.current_suggestions = current_suggestions or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "people_count": self.people_count,
            "dish_count": self.dish_count,
            "soup_count": self.soup_count,
            "avoid_foods": self.avoid_foods,
            "avoid_answered": self.avoid_answered,
            "preferences": self.preferences,
            "preferences_answered": self.preferences_answered,
            "cuisine": self.cuisine,
            "cooking_style": self.cooking_style,
            "current_suggestions": self.current_suggestions,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConversationContext":
        avoid_foods = d.get("avoid_foods")
        preferences = d.get("preferences")
        return cls(
            people_count=d.get("people_count"),
            dish_count=d.get("dish_count"),
            soup_count=d.get("soup_count"),
            avoid_foods=list(set(avoid_foods)) if avoid_foods else [],
            avoid_answered=d.get("avoid_answered", False),
            preferences=list(set(preferences)) if preferences else [],
            preferences_answered=d.get("preferences_answered", False),
            cuisine=d.get("cuisine"),
            cooking_style=d.get("cooking_style"),
            current_suggestions=d.get("current_suggestions") or [],
        )
