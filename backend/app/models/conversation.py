"""
对话状态机模型：多轮推荐流程的状态与上下文
"""
from enum import Enum
from typing import List, Optional, Any, Dict
from dataclasses import dataclass, field


class ConversationState(str, Enum):
    """对话状态：收集阶段 → 确认 → 最终推荐"""
    INITIAL = "INITIAL"
    CONFIRMATION = "CONFIRMATION"
    FINAL_RECOMMENDATION = "FINAL_RECOMMENDATION"


# 三步收集：1=人数+几菜几汤 2=忌口 3=偏好（可扩展）
def get_step_completion(ctx: "ConversationContext") -> Dict[str, bool]:
    """返回三步完成情况，供前端展示"""
    step1 = ctx.people_count is not None and ctx.dish_count is not None
    step2 = getattr(ctx, "avoid_foods_answered", False)
    step3 = getattr(ctx, "preferences_answered", False)
    return {"step1": step1, "step2": step2, "step3": step3}


class ConversationContext:
    """单次会话的上下文；三步：人数+几菜几汤、忌口、偏好"""
    __slots__ = (
        "people_count",
        "dish_count",
        "soup_count",
        "avoid_foods",
        "avoid_foods_answered",
        "preferences",
        "preferences_answered",
        "current_suggestions",
    )

    def __init__(
        self,
        people_count: Optional[int] = None,
        dish_count: Optional[int] = None,
        soup_count: Optional[int] = None,
        avoid_foods: Optional[List[str]] = None,
        avoid_foods_answered: bool = False,
        preferences: Optional[List[str]] = None,
        preferences_answered: bool = False,
        current_suggestions: Optional[List[Dict[str, Any]]] = None,
    ):
        self.people_count = people_count
        self.dish_count = dish_count
        self.soup_count = soup_count if soup_count is not None else 0
        # 使用 set 去重
        self.avoid_foods = list(set(avoid_foods)) if avoid_foods else []
        self.avoid_foods_answered = avoid_foods_answered
        # 使用 set 去重
        self.preferences = list(set(preferences)) if preferences else []
        self.preferences_answered = preferences_answered
        self.current_suggestions = current_suggestions or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "people_count": self.people_count,
            "dish_count": self.dish_count,
            "soup_count": self.soup_count,
            "avoid_foods": self.avoid_foods,
            "avoid_foods_answered": self.avoid_foods_answered,
            "preferences": self.preferences,
            "preferences_answered": self.preferences_answered,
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
            avoid_foods_answered=d.get("avoid_foods_answered", False),
            preferences=list(set(preferences)) if preferences else [],
            preferences_answered=d.get("preferences_answered", False),
            current_suggestions=d.get("current_suggestions") or [],
        )


@dataclass
class ParsedUserIntent:
    """
    解析 LLM 返回的用户意图数据。
    用于类型安全和数据验证。
    """
    people_count: Optional[int] = None
    dish_count: Optional[int] = None
    soup_count: Optional[int] = None
    update_dish_count: bool = False  # 仅当用户明确说「几菜」时为 True，才合并 dish_count
    update_soup_count: bool = False  # 仅当用户明确说「几汤」时为 True，才合并 soup_count
    avoid_foods: List[str] = field(default_factory=list)
    preferences: List[str] = field(default_factory=list)
    no_preferences: bool = False
    no_avoid_foods: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，只包含非 None 的字段"""
        result: Dict[str, Any] = {}
        if self.people_count is not None:
            result["people_count"] = self.people_count
        if self.dish_count is not None:
            result["dish_count"] = self.dish_count
        if self.soup_count is not None:
            result["soup_count"] = self.soup_count
        if self.update_dish_count:
            result["update_dish_count"] = True
        if self.update_soup_count:
            result["update_soup_count"] = True
        if self.avoid_foods:
            result["avoid_foods"] = self.avoid_foods
        if self.preferences:
            result["preferences"] = self.preferences
        if self.no_preferences:
            result["no_preferences"] = self.no_preferences
        if self.no_avoid_foods:
            result["no_avoid_foods"] = self.no_avoid_foods
        return result

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ParsedUserIntent":
        """从字典创建 ParsedUserIntent 实例"""
        return cls(
            people_count=d.get("people_count"),
            dish_count=d.get("dish_count"),
            soup_count=d.get("soup_count"),
            update_dish_count=d.get("update_dish_count", False),
            update_soup_count=d.get("update_soup_count", False),
            avoid_foods=d.get("avoid_foods", []) or [],
            preferences=d.get("preferences", []) or [],
            no_preferences=d.get("no_preferences", False),
            no_avoid_foods=d.get("no_avoid_foods", False),
        )
