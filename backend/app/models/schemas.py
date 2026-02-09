"""
API 请求/响应数据模型（菜谱、错误等）；对话请求在 api/conversation 中单独定义。
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Any


class ErrorResponse(BaseModel):
    """错误响应"""
    detail: str = Field(..., description="错误详情")
    error_type: Optional[str] = Field(None, description="错误类型")
    suggestion: Optional[str] = Field(None, description="解决建议")

# 菜谱存储/展示的固定结构（与导入脚本、前端一致）：
# id, name(已去掉「的做法」), description(已去掉预估烹饪难度行),
# source_path, image_path, category(固定分类), difficulty, servings,
# ingredients, steps(其中 ![](url) 已替换为 [] 内文字), additional_notes.
# 不含: tags（JSON 的 tag 视为分类存为 category）, prep_time/cook_time/total_time_minutes.


class RecipeInfo(BaseModel):
    """菜谱信息（与 RecipeRawSchema 字段一致）"""
    id: str = Field(..., description="菜谱ID")
    name: str = Field(..., description="菜谱名称")
    description: str = Field(..., description="菜谱描述")
    source_path: Optional[str] = Field(None, description="来源路径")
    image_path: Optional[str] = Field(None, description="图片路径")
    category: Optional[str] = Field(None, description="分类")
    difficulty: Optional[int] = Field(None, description="难度星级")
    ingredients: Optional[List[dict]] = Field(None, description="食材列表")
    steps: Optional[List[dict]] = Field(None, description="步骤列表")
    servings: Optional[int] = Field(None, description="份数/人数")
    additional_notes: Optional[List[str]] = Field(None, description="附加说明")
    raw: Optional[dict] = Field(None, description="完整 raw（与 RecipeRawSchema 一致）")
    similarity: Optional[float] = Field(None, description="搜索时的加权相似度，仅列表带 q 时有效")


class RecipeCreateRequest(BaseModel):
    """创建菜谱请求（字段与 RecipeRawSchema 一致）"""
    name: str = Field(..., description="菜谱名称")
    description: str = Field(..., description="菜谱描述")
    source_path: Optional[str] = Field(None, description="来源路径")
    image_path: Optional[str] = Field(None, description="图片路径")
    category: Optional[str] = Field(None, description="分类")
    difficulty: Optional[int] = Field(None, description="难度星级")
    ingredients: Optional[List[dict]] = Field(None, description="食材列表")
    steps: Optional[List[dict]] = Field(None, description="步骤列表")
    servings: Optional[int] = Field(None, description="份数/人数")
    additional_notes: Optional[List[str]] = Field(None, description="附加说明")


class RecipeUpdateRequest(BaseModel):
    """更新菜谱请求（字段与 RecipeRawSchema 一致）"""
    name: str = Field(..., description="菜谱名称")
    description: str = Field(..., description="菜谱描述")
    source_path: Optional[str] = Field(None, description="来源路径")
    image_path: Optional[str] = Field(None, description="图片路径")
    category: Optional[str] = Field(None, description="分类")
    difficulty: Optional[int] = Field(None, description="难度星级")
    ingredients: Optional[List[dict]] = Field(None, description="食材列表")
    steps: Optional[List[dict]] = Field(None, description="步骤列表")
    servings: Optional[int] = Field(None, description="份数/人数")
    additional_notes: Optional[List[str]] = Field(None, description="附加说明")


class RecipeListResponse(BaseModel):
    """菜谱列表响应"""
    recipes: List[RecipeInfo] = Field(..., description="菜谱列表")
    total: int = Field(..., description="总数")


class RecipeOperationResponse(BaseModel):
    """菜谱操作响应"""
    success: bool = Field(..., description="操作是否成功")
    message: str = Field(..., description="操作消息")
    recipe_id: Optional[str] = Field(None, description="菜谱ID")