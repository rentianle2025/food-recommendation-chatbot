#!/usr/bin/env python3
"""
初始化向量数据库并添加菜谱数据
"""
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_db_service import get_vector_db_service

# 菜谱数据
recipes = [
    {
      "id": "main001",
      "name": "宫保鸡丁",
      "description": "经典川菜，口味麻辣鲜香，鸡肉嫩滑，花生香脆",
      "category": "肉菜",
      "type": "主菜",
      "tags": ["川菜", "辣", "鸡肉", "下饭菜", "快手菜"],
      "cooking_time": 25,
      "difficulty": "中等",
      "spiciness": "中辣",
      "nutrition": {
        "calories": 320,
        "protein": "高",
        "carbs": "中等",
        "fat": "中等"
      },
      "meal_role": "主菜"
    },
    {
      "id": "veg001",
      "name": "蒜蓉西兰花",
      "description": "清淡爽口的素菜，蒜香浓郁，西兰花翠绿爽脆",
      "category": "素菜",
      "type": "配菜",
      "tags": ["素菜", "清淡", "蔬菜", "健康", "快手菜"],
      "cooking_time": 10,
      "difficulty": "简单",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 80,
        "protein": "中等",
        "carbs": "低",
        "fat": "低"
      },
      "meal_role": "配菜"
    },
    {
      "id": "soup001",
      "name": "西红柿鸡蛋汤",
      "description": "经典家常汤，酸甜可口，简单易做",
      "category": "汤羹",
      "type": "汤",
      "tags": ["汤", "家常", "鸡蛋", "番茄", "快手菜"],
      "cooking_time": 15,
      "difficulty": "简单",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 120,
        "protein": "中等",
        "carbs": "低",
        "fat": "低"
      },
      "meal_role": "汤"
    },
    {
      "id": "main002",
      "name": "糖醋排骨",
      "description": "江浙名菜，色泽红亮，酸甜可口，肉质酥烂",
      "category": "肉菜",
      "type": "主菜",
      "tags": ["江浙菜", "酸甜", "猪肉", "宴客菜"],
      "cooking_time": 45,
      "difficulty": "中等",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 380,
        "protein": "高",
        "carbs": "高",
        "fat": "高"
      },
      "meal_role": "主菜"
    },
    {
      "id": "staple001",
      "name": "蛋炒饭",
      "description": "家常主食，金黄诱人，简单美味",
      "category": "主食",
      "type": "米饭",
      "tags": ["主食", "米饭", "鸡蛋", "快手菜", "剩饭利用"],
      "cooking_time": 10,
      "difficulty": "简单",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 280,
        "protein": "中等",
        "carbs": "高",
        "fat": "中等"
      },
      "meal_role": "主食"
    },
    {
      "id": "dessert001",
      "name": "芒果布丁",
      "description": "香甜清爽的甜品，芒果味浓郁，口感细腻",
      "category": "甜品",
      "type": "冷饮",
      "tags": ["甜品", "水果", "冷饮", "夏季", "简单"],
      "cooking_time": 20,
      "difficulty": "简单",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 180,
        "protein": "低",
        "carbs": "高",
        "fat": "低"
      },
      "meal_role": "甜品"
    },
    {
      "id": "veg002",
      "name": "麻婆豆腐",
      "description": "经典川菜，麻辣鲜香，豆腐嫩滑入味",
      "category": "素菜",
      "type": "主菜",
      "tags": ["川菜", "辣", "豆腐", "下饭菜", "素食"],
      "cooking_time": 20,
      "difficulty": "中等",
      "spiciness": "重辣",
      "nutrition": {
        "calories": 200,
        "protein": "高",
        "carbs": "中等",
        "fat": "中等"
      },
      "meal_role": "主菜"
    },
    {
      "id": "soup002",
      "name": "玉米排骨汤",
      "description": "营养丰富的滋补汤，玉米清甜，排骨鲜香",
      "category": "汤羹",
      "type": "汤",
      "tags": ["汤", "滋补", "排骨", "玉米", "营养"],
      "cooking_time": 60,
      "difficulty": "中等",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 250,
        "protein": "高",
        "carbs": "中等",
        "fat": "中等"
      },
      "meal_role": "汤"
    },
    {
      "id": "main003",
      "name": "清蒸鲈鱼",
      "description": "粤菜经典，鱼肉鲜嫩，清淡健康",
      "category": "海鲜",
      "type": "主菜",
      "tags": ["粤菜", "清淡", "鱼", "健康", "宴客菜"],
      "cooking_time": 20,
      "difficulty": "中等",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 180,
        "protein": "高",
        "carbs": "低",
        "fat": "低"
      },
      "meal_role": "主菜"
    },
    {
      "id": "staple002",
      "name": "葱油拌面",
      "description": "上海特色面食，葱香浓郁，简单美味",
      "category": "主食",
      "type": "面食",
      "tags": ["主食", "面食", "上海菜", "快手菜", "简单"],
      "cooking_time": 15,
      "difficulty": "简单",
      "spiciness": "不辣",
      "nutrition": {
        "calories": 300,
        "protein": "中等",
        "carbs": "高",
        "fat": "中等"
      },
      "meal_role": "主食"
    }
  ]

def _doc_text(recipe):
    """用于向量化的文档文本：包含名称、描述、分类、餐食角色、标签，便于「湖南菜」「两菜一汤」等语义检索。"""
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


def init_vector_db():
    """初始化向量数据库并添加菜谱数据。文档含分类/餐食角色/标签便于语义与结构检索；metadata 含 meal_role 等便于按「几菜几汤」过滤。"""
    print("初始化向量数据库...")

    try:
        vector_db_service = get_vector_db_service()
        collection = vector_db_service.get_collection()

        count = collection.count()
        print(f"当前集合中的文档数量: {count}")

        if count > 0:
            print("向量数据库已初始化，跳过添加数据")
            return

        documents = []
        metadatas = []
        ids = []

        for recipe in recipes:
            document = _doc_text(recipe)
            documents.append(document)

            metadata = {
                "name": recipe["name"],
                "description": recipe["description"],
                "ingredients": recipe.get("ingredients") or "见详情",
                "steps": recipe.get("steps") or "见详情",
                "category": recipe.get("category") or "",
                "meal_role": recipe.get("meal_role") or "",
                "tags": ", ".join(recipe.get("tags") or []),
            }
            metadatas.append(metadata)
            ids.append(recipe["id"])

        if documents:
            collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids,
            )
            print(f"成功添加 {len(documents)} 个菜谱到向量数据库（含 category/meal_role/tags）")

            new_count = collection.count()
            print(f"添加后集合中的文档数量: {new_count}")
        else:
            print("没有菜谱数据需要添加")

    except Exception as e:
        print(f"初始化向量数据库失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    init_vector_db()
