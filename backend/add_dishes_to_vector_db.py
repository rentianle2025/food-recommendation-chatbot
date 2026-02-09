#!/usr/bin/env python3
"""
将 app/data/chinese_dishes 中的常见中国菜品追加到向量数据库，用于测试 chat/RAG 推荐。
已存在的 id 会跳过，不重复添加。
运行：在 backend 目录下执行 python add_dishes_to_vector_db.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_db_service import get_vector_db_service
from app.data.chinese_dishes import CHINESE_DISHES


def _doc_text(recipe):
    """与 init_vector_db 一致的文档文本，便于向量检索。"""
    parts = [
        recipe["name"],
        recipe["description"],
        f"分类:{recipe.get('category','')}",
        f"餐食角色:{recipe.get('meal_role','')}",
    ]
    if recipe.get("tags"):
        parts.append(" ".join(recipe["tags"]))
    ing = recipe.get("ingredients") or "见详情"
    steps = recipe.get("steps") or "见详情"
    parts.extend([f"食材:{ing}", f"步骤:{steps}"])
    return "\n".join(parts)


def add_chinese_dishes():
    try:
        vector_db_service = get_vector_db_service()
        collection = vector_db_service.get_collection()
        total_before = collection.count()

        # 获取已有 id，避免重复（limit 覆盖当前库规模即可）
        existing = collection.get(limit=10000)
        existing_ids = set(existing.get("ids") or [])

        to_add = [r for r in CHINESE_DISHES if r["id"] not in existing_ids]
        if not to_add:
            print(f"向量库中已包含全部 {len(CHINESE_DISHES)} 道中国菜品，无需重复添加。")
            return

        documents = []
        metadatas = []
        ids = []
        for recipe in to_add:
            documents.append(_doc_text(recipe))
            metadatas.append({
                "name": recipe["name"],
                "description": recipe["description"],
                "ingredients": recipe.get("ingredients") or "见详情",
                "steps": recipe.get("steps") or "见详情",
                "category": recipe.get("category") or "",
                "meal_role": recipe.get("meal_role") or "",
                "tags": ", ".join(recipe.get("tags") or []),
            })
            ids.append(recipe["id"])

        collection.add(documents=documents, metadatas=metadatas, ids=ids)
        total_after = collection.count()
        print(f"成功向向量库添加 {len(to_add)} 道中国菜品（跳过已存在 {len(CHINESE_DISHES) - len(to_add)} 道）。")
        print(f"添加前: {total_before} 条，添加后: {total_after} 条。")
    except Exception as e:
        print(f"添加失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    add_chinese_dishes()
