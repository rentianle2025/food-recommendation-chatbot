"""
菜谱相关路由
"""
from fastapi import APIRouter, HTTPException, Query
import logging

from ..models.schemas import (
    RecipeInfo,
    ErrorResponse,
    RecipeCreateRequest,
    RecipeUpdateRequest,
    RecipeListResponse,
    RecipeOperationResponse
)
from ..services.vector_db_service import (
    get_recipe_by_id,
    create_recipe,
    update_recipe,
    delete_recipe,
    list_recipes,
)

# 创建路由
router = APIRouter(prefix="/api/recipes", tags=["recipes"])

logger = logging.getLogger(__name__)

@router.post("", response_model=RecipeOperationResponse)
async def create_recipe_api(recipe_data: RecipeCreateRequest):
    """
    创建新菜谱
    
    创建一个新的菜谱并添加到向量数据库中
    """
    try:
        import uuid
        
        # 生成唯一ID
        recipe_id = str(uuid.uuid4())
        
        recipe_dict = {
            "name": recipe_data.name,
            "description": recipe_data.description,
            "source_path": recipe_data.source_path,
            "image_path": recipe_data.image_path,
            "category": recipe_data.category,
            "difficulty": recipe_data.difficulty,
            "ingredients": recipe_data.ingredients,
            "steps": recipe_data.steps,
            "servings": recipe_data.servings,
            "additional_notes": recipe_data.additional_notes,
        }
        success = create_recipe(recipe_id, recipe_dict)
        
        if success:
            return RecipeOperationResponse(
                success=True,
                message=f"菜谱创建成功",
                recipe_id=recipe_id
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    detail="菜谱创建失败",
                    error_type="create_error",
                    suggestion="请稍后重试"
                ).model_dump()
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"创建菜谱失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                detail="创建菜谱失败",
                error_type="internal_error",
                suggestion="请稍后重试"
            ).model_dump()
        )


@router.put("/{recipe_id}", response_model=RecipeOperationResponse)
async def update_recipe_api(recipe_id: str, recipe_data: RecipeUpdateRequest):
    """
    更新菜谱
    
    更新现有的菜谱信息
    """
    try:
        
        # 检查菜谱是否存在
        existing_recipe = get_recipe_by_id(recipe_id)
        if not existing_recipe:
            raise HTTPException(
                status_code=404,
                detail=ErrorResponse(
                    detail="菜谱不存在",
                    error_type="not_found",
                    suggestion="请检查菜谱ID是否正确"
                ).model_dump()
            )
        
        recipe_dict = {
            "name": recipe_data.name,
            "description": recipe_data.description,
            "source_path": recipe_data.source_path,
            "image_path": recipe_data.image_path,
            "category": recipe_data.category,
            "difficulty": recipe_data.difficulty,
            "ingredients": recipe_data.ingredients,
            "steps": recipe_data.steps,
            "servings": recipe_data.servings,
            "additional_notes": recipe_data.additional_notes,
        }
        success = update_recipe(recipe_id, recipe_dict)
        
        if success:
            return RecipeOperationResponse(
                success=True,
                message=f"菜谱更新成功",
                recipe_id=recipe_id
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    detail="菜谱更新失败",
                    error_type="update_error",
                    suggestion="请稍后重试"
                ).model_dump()
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"更新菜谱失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                detail="更新菜谱失败",
                error_type="internal_error",
                suggestion="请稍后重试"
            ).model_dump()
        )


@router.delete("/{recipe_id}", response_model=RecipeOperationResponse)
async def delete_recipe_api(recipe_id: str):
    """
    删除菜谱
    
    从向量数据库中删除指定的菜谱
    """
    try:
        
        # 检查菜谱是否存在
        existing_recipe = get_recipe_by_id(recipe_id)
        if not existing_recipe:
            raise HTTPException(
                status_code=404,
                detail=ErrorResponse(
                    detail="菜谱不存在",
                    error_type="not_found",
                    suggestion="请检查菜谱ID是否正确"
                ).model_dump()
            )
        
        # 调用向量数据库服务删除菜谱
        success = delete_recipe(recipe_id)
        
        if success:
            return RecipeOperationResponse(
                success=True,
                message=f"菜谱删除成功",
                recipe_id=recipe_id
            )
        else:
            raise HTTPException(
                status_code=500,
                detail=ErrorResponse(
                    detail="菜谱删除失败",
                    error_type="delete_error",
                    suggestion="请稍后重试"
                ).model_dump()
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除菜谱失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                detail="删除菜谱失败",
                error_type="internal_error",
                suggestion="请稍后重试"
            ).model_dump()
        )


@router.get("", response_model=RecipeListResponse)
async def list_recipes_api(
    limit: int = Query(default=24, ge=1, le=200, description="每页数量"),
    offset: int = Query(default=0, ge=0, description="偏移量（(page-1)*limit）"),
    q: str = Query(default="", description="搜索关键字（语义检索）"),
):
    """
    获取菜谱列表
    
    支持分页与搜索（q）
    """
    try:
        
        # 调用向量数据库服务获取菜谱列表
        result = list_recipes(limit=limit, offset=offset, q=q)
        recipes = result.get("recipes") or []
        total = int(result.get("total") or 0)
        logger.info("list_recipes q=%r -> %d 条", q or "(无搜索)", len(recipes))

        # 转为 Pydantic 响应模型
        recipe_infos = []
        for recipe in recipes:
            sim = recipe.get("similarity")
            recipe_info = RecipeInfo(
                id=recipe["id"],
                name=recipe["name"],
                description=recipe["description"],
                source_path=recipe.get("source_path"),
                image_path=recipe.get("image_path"),
                category=recipe.get("category"),
                difficulty=recipe.get("difficulty"),
                ingredients=recipe.get("ingredients"),
                steps=recipe.get("steps"),
                servings=recipe.get("servings"),
                additional_notes=recipe.get("additional_notes"),
                raw=recipe.get("raw"),
                similarity=float(sim) if sim is not None else None,
            )
            recipe_infos.append(recipe_info)

        return RecipeListResponse(
            recipes=recipe_infos,
            total=total
        )
        
    except Exception as e:
        logger.error(f"获取菜谱列表失败: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=ErrorResponse(
                detail="获取菜谱列表失败",
                error_type="internal_error",
                suggestion="请稍后重试"
            ).model_dump()
        )
