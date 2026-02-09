#!/usr/bin/env python3
"""
从 all_recipes.json 导入菜谱到向量库。按固定 schema 清洗后写入 metadata.raw_json。
Schema：id, name(去「的做法」), description(去预估难度行), source_path, image_path,
category, difficulty, servings, ingredients, steps, additional_notes；
不包含 tags（JSON 里的 tag 视为分类，只存 category）、prep_time_minutes/cook_time_minutes/total_time_minutes。
ingredients/steps 中 ![](url) / [](url) 替换为 [] 内文字。

注意：若在 app/core/config.py 中修改了 EMBEDDING_MODEL（例如改用 BAAI/bge-m3 中文模型），
需重新执行本脚本以用新模型重新生成向量；否则会因 embedding 不一致导致搜索异常。
"""
import os
import sys
import json
import re

# 固定分类（与前端下拉一致）
RECIPE_CATEGORIES = [
    "素菜", "荤菜", "水产", "早餐", "主食", "半成品加工",
    "汤与粥", "饮料", "酱料和其它材料", "甜品",
]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app.services.vector_db_service import (
    get_vector_db_service,
    build_recipe_document_for_embedding,
    build_recipe_document_title,
    build_recipe_document_ingredients,
)


def _strip_suffix(s: str, suffix: str) -> str:
    if not s or not isinstance(s, str):
        return s or ""
    return s.strip().removesuffix(suffix).strip() if s.strip().endswith(suffix) else s.strip()


def _remove_estimated_difficulty_line(text: str) -> str:
    if not text or not isinstance(text, str):
        return text or ""
    lines = [line for line in text.splitlines()
             if not re.search(r"预估\s*烹饪\s*难度\s*[:：]\s*[★⭐*]{1,10}\s*$", line.strip())]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines).strip())


def _replace_md_image_with_alt(text: str) -> str:
    """![alt](url) -> alt；[文字](url) -> 文字"""
    if not text or not isinstance(text, str):
        return text or ""
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)  # 图片
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)   # 普通链接
    return text


def _apply_md_image_to_obj(obj, text_keys):
    for key in text_keys:
        if key in obj and obj[key]:
            obj[key] = _replace_md_image_with_alt(obj[key])
    return obj


def normalize_recipe(raw: dict) -> dict:
    """将单条原始 JSON 转为固定 schema（同上注释）。"""
    name = (raw.get("name") or "未命名").strip()
    name = _strip_suffix(name, "的做法")
    desc = raw.get("description") or ""
    desc = _remove_estimated_difficulty_line(desc)

    ingredients = []
    for it in raw.get("ingredients") or []:
        if isinstance(it, dict):
            item = dict(it)
            _apply_md_image_to_obj(item, ["text_quantity", "name", "notes"])
            ingredients.append(item)
        else:
            ingredients.append(it)

    steps = []
    for st in raw.get("steps") or []:
        if isinstance(st, dict):
            item = dict(st)
            _apply_md_image_to_obj(item, ["description"])
            steps.append(item)
        else:
            steps.append(st)

    # 分类：优先 raw.category，否则取 raw.tags 第一项（tag 即分类）
    cat = raw.get("category")
    if not cat and raw.get("tags"):
        cat = raw["tags"][0] if isinstance(raw["tags"], list) and raw["tags"] else None
    if cat and cat not in RECIPE_CATEGORIES:
        cat = cat.strip() or None  # 原样保留，便于后续人工归入固定分类

    return {
        "id": raw.get("id") or f"recipe-{hash(name) % 10**8}",
        "name": name,
        "description": desc,
        "source_path": raw.get("source_path"),
        "image_path": raw.get("image_path"),
        "category": cat,
        "difficulty": raw.get("difficulty"),
        "servings": raw.get("servings"),
        "ingredients": ingredients,
        "steps": steps,
        "additional_notes": raw.get("additional_notes") or [],
    }


def load_recipes_from_json(json_path: str, clear_first: bool = True, batch_size: int = 100) -> None:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else [data]
    recipes = []
    seen = set()
    for r in items:
        norm = normalize_recipe(r)
        rid = norm["id"]
        if rid in seen:
            rid = f"{rid}-{len(seen)}"
            norm["id"] = rid
        seen.add(rid)
        recipes.append(norm)
    print(f"已解析 {len(recipes)} 条菜谱")

    # 与 vector_db_service 一致：三个 collection 分别存「完整 / 标题 / 食材」，搜索时加权融合
    svc = get_vector_db_service()
    if clear_first:
        # 删除并重建 collection，避免切换 embedding 模型后维度不一致（如 384 vs 512）
        svc.delete_and_reset_collections()
        print("已删除旧 collection，将使用当前 embedding 模型重建")
    coll = svc.get_collection()           # recipes：完整文档，用于 full 通道
    coll_titles = svc._get_titles_collection()      # recipe_titles：仅标题，用于 name 加权
    coll_ingredients = svc._get_ingredients_collection()  # recipe_ingredients：仅食材，用于 ingredients 加权

    for i in range(0, len(recipes), batch_size):
        batch = recipes[i : i + batch_size]
        ids = [r["id"] for r in batch]
        docs_full = [build_recipe_document_for_embedding(r) for r in batch]
        docs_title = [build_recipe_document_title(r) for r in batch]
        docs_ing = [build_recipe_document_ingredients(r) for r in batch]
        metas_full = [{"raw_json": json.dumps(r, ensure_ascii=False)} for r in batch]
        metas_ref = [{"recipe_id": rid} for rid in ids]
        coll.add(ids=ids, documents=docs_full, metadatas=metas_full)
        coll_titles.add(ids=ids, documents=docs_title, metadatas=metas_ref)
        coll_ingredients.add(ids=ids, documents=docs_ing, metadatas=metas_ref)
        print(f"已写入 {min(i + batch_size, len(recipes))}/{len(recipes)} 条")
    print(f"完成。recipes={coll.count()}, recipe_titles={coll_titles.count()}, recipe_ingredients={coll_ingredients.count()}")


if __name__ == "__main__":
    default_path = os.path.join(os.path.dirname(__file__), "all_recipes.json")
    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    if not os.path.isfile(path):
        print(f"文件不存在: {path}")
        sys.exit(1)
    load_recipes_from_json(path, clear_first=True)
