"""
向量数据库服务
"""
import chromadb
import logging
import random
import time
from chromadb.config import Settings
from typing import List, Dict, Optional, Any

# 在模块级别显式导入 sentence_transformers，确保 ChromaDB 可以找到它
try:
    import sentence_transformers  # type: ignore
    _SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMERS_AVAILABLE = False  # 如果未安装，设为 False

from ..core.config import settings
from ..core.messages import CATEGORY_SOUP, CATEGORIES_MEAT, CATEGORIES_VEGETARIAN

logger = logging.getLogger(__name__)


def _find_local_model_path(model_name: str) -> Optional[str]:
    """
    查找本地缓存的模型路径。
    优先从项目目录 backend/models/ 查找，如果不存在则从 ~/.cache/huggingface/hub 查找。
    返回实际的模型目录路径（包含所有模型文件的目录），如果未找到则返回 None。
    """
    import os
    
    model_cache_name = model_name.replace("/", "--")  # BAAI/bge-small-zh-v1.5 -> BAAI--bge-small-zh-v1.5
    
    # 1. 优先检查项目目录 backend/models/<model_name>/
    # 获取 backend 目录的绝对路径
    current_file = os.path.abspath(__file__)  # vector_db_service.py 的路径
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))  # 回到 backend 目录
    project_model_dir = os.path.join(backend_dir, "models", model_cache_name)
    
    if os.path.exists(project_model_dir):
        # 检查是否是直接的模型目录（包含 modules.json 等文件）
        if os.path.exists(os.path.join(project_model_dir, "modules.json")):
            logger.info("在项目目录找到模型: %s", project_model_dir)
            return project_model_dir
        # 或者检查是否有 snapshots 子目录（兼容 Hugging Face 缓存结构）
        snapshots_dir = os.path.join(project_model_dir, "snapshots")
        if os.path.exists(snapshots_dir):
            snapshots = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
            if snapshots:
                model_path = os.path.join(snapshots_dir, snapshots[0])
                logger.info("在项目目录找到模型: %s", model_path)
                return model_path
    
    # 2. 如果项目目录没有，检查 ~/.cache/huggingface/hub（作为备选）
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_cache_base = os.path.join(cache_dir, f"models--{model_cache_name}")
    
    if os.path.exists(model_cache_base):
        # Hugging Face 缓存结构：models--BAAI--bge-small-zh-v1.5/snapshots/<hash>/
        snapshots_dir = os.path.join(model_cache_base, "snapshots")
        if os.path.exists(snapshots_dir):
            snapshots = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
            if snapshots:
                model_path = os.path.join(snapshots_dir, snapshots[0])
                logger.info("在 ~/.cache 找到模型: %s（建议复制到项目目录 backend/models/）", model_path)
                return model_path
    
    return None


def _check_model_files_complete(model_path: str) -> bool:
    """检查模型文件是否完整。"""
    import os
    
    required_files = [
        "modules.json",
        "config.json",
    ]
    
    # 模型权重文件（至少需要一个）
    weight_files = [
        "pytorch_model.bin",
        "model.safetensors",
        "model.safetensors.index.json",  # 分片模型
    ]
    
    # 检查必需文件
    for file in required_files:
        file_path = os.path.join(model_path, file)
        if not os.path.exists(file_path):
            logger.debug("模型文件缺失: %s", file_path)
            return False
    
    # 检查权重文件（至少需要一个）
    has_weight = False
    for weight_file in weight_files:
        file_path = os.path.join(model_path, weight_file)
        if os.path.exists(file_path):
            has_weight = True
            break
    
    if not has_weight:
        logger.debug("模型权重文件缺失")
        return False
    
    return True


def _get_embedding_function():  # type: () -> Any
    """
    配置 EMBEDDING_MODEL 且可用时返回 SentenceTransformer，否则 None（Chroma 默认）。
    完全本地化：只使用本地路径加载模型，不访问 Hugging Face。
    """
    model = getattr(settings, "EMBEDDING_MODEL", None)
    if not model or not str(model).strip():
        logger.info("未配置 EMBEDDING_MODEL，使用 Chroma 默认 embedding（完全本地化，无需网络）")
        return None
    
    # 如果配置的是本地路径（以 / 或 ./ 开头），直接使用
    model_path = model.strip()
    is_local_path = model_path.startswith("/") or model_path.startswith("./") or model_path.startswith("../")
    
    if not is_local_path:
        # 尝试查找本地缓存的模型
        local_model_path = _find_local_model_path(model)
        if local_model_path:
            model_path = local_model_path
            logger.info("找到本地缓存的模型: %s -> %s", model, model_path)
        else:
            logger.warning("模型 %s 未在本地缓存，将使用 Chroma 默认 embedding（完全本地化）", model)
            return None
    
    # 检查模型文件完整性
    import os
    if not os.path.exists(model_path):
        logger.warning("模型路径不存在: %s，将使用 Chroma 默认 embedding", model_path)
        return None
    
    if not _check_model_files_complete(model_path):
        logger.warning("模型文件不完整: %s，将使用 Chroma 默认 embedding", model_path)
        return None
    
    try:
        import os
        
        # 检查 sentence_transformers 是否可用（已在模块级别导入）
        if not _SENTENCE_TRANSFORMERS_AVAILABLE:
            logger.error("sentence_transformers 未安装，请运行: pip install sentence-transformers")
            return None
        
        # 再次导入以确保在 sys.modules 中
        import sentence_transformers  # type: ignore
        logger.debug("sentence_transformers 已导入: %s", getattr(sentence_transformers, '__version__', 'unknown'))
        
        from chromadb.utils import embedding_functions
        
        # 设置环境变量，强制只使用本地文件，禁止访问 Hugging Face
        original_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        original_transformers_offline = os.environ.get("TRANSFORMERS_OFFLINE")
        
        os.environ["HF_HUB_OFFLINE"] = "1"  # Hugging Face Hub 离线模式
        os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Transformers 离线模式
        
        # 使用本地绝对路径加载（避免访问 Hugging Face）
        # ChromaDB 的 SentenceTransformerEmbeddingFunction 支持传入本地路径
        logger.info("使用本地路径加载 embedding 模型: %s（完全本地化，不访问网络）", model_path)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_path)
        
        # 恢复环境变量
        if original_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = original_hf_offline
        if original_transformers_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = original_transformers_offline
        
        logger.info("✅ 成功加载本地 embedding 模型: %s", model_path)
        return ef
    except Exception as e:
        logger.warning("加载本地 embedding 模型失败: %s，错误: %s，将使用 Chroma 默认（完全本地化）", model_path, str(e))
        # 恢复环境变量
        import os
        original_hf_offline = os.environ.get("HF_HUB_OFFLINE")
        original_transformers_offline = os.environ.get("TRANSFORMERS_OFFLINE")
        if original_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = original_hf_offline
        if original_transformers_offline is None:
            os.environ.pop("TRANSFORMERS_OFFLINE", None)
        else:
            os.environ["TRANSFORMERS_OFFLINE"] = original_transformers_offline
        return None


def _coerce_optional_int(value: Any) -> Optional[int]:
    """将 metadata 中可能为 str/'' 的数字字段转为 Optional[int]。"""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if s == "":
            return None
        try:
            return int(float(s))
        except ValueError:
            return None
    return None

def _parse_raw_json(metadata: Dict) -> Dict:
    """从 metadata.raw_json 解析原始对象；失败则返回空 dict。"""
    raw_json = metadata.get("raw_json")
    if not raw_json:
        return {}
    if isinstance(raw_json, dict):
        return raw_json
    if isinstance(raw_json, str):
        s = raw_json.strip()
        if not s:
            return {}
        try:
            import json
            return json.loads(s)
        except Exception:
            return {}
    return {}

def _extract_structured_fields_from_raw(raw: Dict) -> Dict:
    """从 raw_json 提取结构化字段（与 RecipeRawSchema 一致）。"""
    ingredients = raw.get("ingredients") if isinstance(raw.get("ingredients"), list) else None
    steps = raw.get("steps") if isinstance(raw.get("steps"), list) else None
    servings_int = _coerce_optional_int(raw.get("servings"))
    return {
        "ingredients": ingredients,
        "steps": steps,
        "servings": servings_int,
        "source_path": raw.get("source_path"),
        "image_path": raw.get("image_path"),
        "additional_notes": raw.get("additional_notes") if isinstance(raw.get("additional_notes"), list) else None,
        "raw": raw if raw else None,
    }


# 多 Collection：标题、食材、完整 分开搜索后加权融合
_COLLECTION_PRIMARY = "recipes"
_COLLECTION_TITLES = "recipe_titles"
_COLLECTION_INGREDIENTS = "recipe_ingredients"
_WEIGHT_TITLE = 0.5
_WEIGHT_INGREDIENTS = 0.3
_WEIGHT_FULL = 0.2
_DESC_MAX_CHARS = 200
_INGREDIENT_MAX_ITEMS = 40

# 与 core.messages 一致，便于本地判断
_CATEGORY_SOUP_CONgee = CATEGORY_SOUP


def build_recipe_document_title(recipe: Dict) -> str:
    """仅标题，用于 recipe_titles 集合。"""
    name = (recipe.get("name") or "").strip() or "未命名"
    return name


def build_recipe_document_ingredients(recipe: Dict) -> str:
    """仅食材文本，用于 recipe_ingredients 集合。"""
    ing_list = recipe.get("ingredients") or []
    lines = []
    for it in ing_list[:_INGREDIENT_MAX_ITEMS]:
        if isinstance(it, dict):
            lines.append(it.get("text_quantity") or it.get("name") or "")
        else:
            lines.append(str(it))
    return " ".join(str(x).strip() for x in lines if str(x).strip()) or "无"


def build_recipe_document_for_embedding(recipe: Dict) -> str:
    """
    完整版文档（标题 + 分类 + 食材 + 描述截断），用于主集合 recipes 与「完整」搜索通道。
    """
    name = (recipe.get("name") or "").strip() or "未命名"
    parts = ["菜名 " + name]
    cat = (recipe.get("category") or "").strip()
    if cat:
        parts.append("分类 " + cat)
    ing_text = build_recipe_document_ingredients(recipe)
    if ing_text != "无":
        parts.append("食材 " + ing_text)
    desc = (recipe.get("description") or "").strip()
    if desc:
        if len(desc) > _DESC_MAX_CHARS:
            desc = desc[:_DESC_MAX_CHARS].rstrip() + "…"
        parts.append("描述 " + desc)
    return "\n".join(parts)


def _get_or_create_collection(client, name: str, ef):
    try:
        return client.get_or_create_collection(name=name, metadata={"description": name}, embedding_function=ef)
    except ValueError as e:
        if "embedding function" in str(e).lower() and "conflict" in str(e).lower():
            client.delete_collection(name=name)
            if ef is None:
                try:
                    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
                    ef = DefaultEmbeddingFunction()
                except Exception:
                    pass
            return client.create_collection(name=name, metadata={"description": name}, embedding_function=ef)
        raise


class VectorDBService:
    """向量数据库服务类：主集合 recipes + 标题/食材独立集合，搜索时加权融合。"""
    
    def __init__(self):
        self.client = None
        self.collection = None
        self.collection_titles = None
        self.collection_ingredients = None
    
    def initialize(self):
        try:
            self.client = chromadb.PersistentClient(
                path="./chroma_db",
                settings=Settings(anonymized_telemetry=False)
            )
            ef = _get_embedding_function()
            self.collection = _get_or_create_collection(self.client, _COLLECTION_PRIMARY, ef)
            self.collection_titles = _get_or_create_collection(self.client, _COLLECTION_TITLES, ef)
            self.collection_ingredients = _get_or_create_collection(self.client, _COLLECTION_INGREDIENTS, ef)
        except Exception as e:
            logger.error("向量数据库初始化失败: %s", e)
            raise
    
    def get_collection(self):
        if not self.collection:
            self.initialize()
        return self.collection

    def _get_titles_collection(self):
        if not self.collection_titles:
            self.initialize()
        return self.collection_titles

    def _get_ingredients_collection(self):
        if not self.collection_ingredients:
            self.initialize()
        return self.collection_ingredients

    def clear_collection(self, batch_size: int = 500) -> int:
        """清空主集合及标题、食材集合（仅删文档，不改变 collection 维度）。"""
        try:
            total = 0
            for coll in (self.get_collection(), self._get_titles_collection(), self._get_ingredients_collection()):
                result = coll.get()
                ids = result.get("ids") or []
                n = len(ids)
                if n == 0:
                    continue
                for i in range(0, n, batch_size):
                    coll.delete(ids=ids[i : i + batch_size])
                total += n
            return total
        except Exception as e:
            logger.error("清空集合失败: %s", e)
            raise

    def delete_and_reset_collections(self) -> None:
        """删除三个 collection 并清空缓存，下次 get_collection 会用当前 embedding 重建（用于切换模型时解决维度不一致）。"""
        if self.client is None:
            self.initialize()
        for name in (_COLLECTION_PRIMARY, _COLLECTION_TITLES, _COLLECTION_INGREDIENTS):
            try:
                self.client.delete_collection(name=name)
                logger.info("已删除 collection: %s", name)
            except Exception as e:
                if "does not exist" not in str(e).lower():
                    logger.warning("删除 collection %s 时: %s", name, e)
        self.collection = None
        self.collection_titles = None
        self.collection_ingredients = None

    def search_recipes(
        self,
        query: str,
        n_results: int = 3,
        min_similarity: Optional[float] = None,
        dedupe_by_name: bool = True
    ) -> List[Dict]:
        """
        搜索相似菜谱；可按相似度阈值过滤并按菜名去重。

        Args:
            query: 搜索关键词
            n_results: 返回结果数量
            min_similarity: 最低相似度，低于此值的结果不返回；默认使用 settings.RAG_MIN_SIMILARITY
            dedupe_by_name: 是否按菜名去重，避免高度相似的同名/近似菜重复

        Returns:
            相似菜谱列表
        """
        try:
            min_sim = min_similarity if min_similarity is not None else getattr(settings, "RAG_MIN_SIMILARITY", 0.15)
            primary = self.get_collection()
            total = primary.count()
            if total == 0:
                return []
            query_n = min(total, max(150, n_results * 20))

            # 标题、食材、完整 分别查询
            title_res = self._get_titles_collection().query(
                query_texts=[query], n_results=query_n, include=["distances"]
            )
            ing_res = self._get_ingredients_collection().query(
                query_texts=[query], n_results=query_n, include=["distances"]
            )
            full_res = primary.query(
                query_texts=[query], n_results=query_n, include=["distances"]
            )

            # 加权融合：按通道相似度做归一化加权平均，避免某通道缺失导致分数偏小
            title_sim: Dict[str, float] = {}
            ing_sim: Dict[str, float] = {}
            full_sim: Dict[str, float] = {}
            title_ids = title_res.get("ids", [[]])[0] or []
            title_dists = title_res.get("distances", [[]])[0] or []
            ing_ids = ing_res.get("ids", [[]])[0] or []
            ing_dists = ing_res.get("distances", [[]])[0] or []
            full_ids = full_res.get("ids", [[]])[0] or []
            full_dists = full_res.get("distances", [[]])[0] or []
            for rid, d in zip(title_ids, title_dists):
                title_sim[rid] = 1 - float(d)
            for rid, d in zip(ing_ids, ing_dists):
                ing_sim[rid] = 1 - float(d)
            for rid, d in zip(full_ids, full_dists):
                full_sim[rid] = 1 - float(d)
            # debug: 采样原始 distance 与 similarity，排查大量为 1 的原因
            def _sample_log(name: str, ids: list, dists: list, sim_dict: Dict[str, float], top: int = 3):
                for i in range(min(top, len(ids))):
                    rid = ids[i] if i < len(ids) else None
                    dist = float(dists[i]) if i < len(dists) else None
                    sim = sim_dict.get(rid) if rid else None
                    logger.debug("[search_recipes] %s 第%d条: id=%s distance=%s -> sim=%s", name, i + 1, rid, dist, sim)
            _sample_log("title", title_ids, title_dists, title_sim)
            _sample_log("ingredients", ing_ids, ing_dists, ing_sim)
            _sample_log("full", full_ids, full_dists, full_sim)

            def _weighted_similarity(rid: str) -> float:
                s = 0.0
                w = 0.0
                if rid in title_sim:
                    s += _WEIGHT_TITLE * title_sim[rid]
                    w += _WEIGHT_TITLE
                if rid in ing_sim:
                    s += _WEIGHT_INGREDIENTS * ing_sim[rid]
                    w += _WEIGHT_INGREDIENTS
                if rid in full_sim:
                    s += _WEIGHT_FULL * full_sim[rid]
                    w += _WEIGHT_FULL
                return (s / w) if w > 0 else 0.0

            all_ids = set(title_sim.keys()) | set(ing_sim.keys()) | set(full_sim.keys())
            scores = {rid: _weighted_similarity(rid) for rid in all_ids}
            # debug: 前几条加权 score
            ordered_ids = sorted(scores.keys(), key=lambda x: -scores[x])
            for i, rid in enumerate(ordered_ids[:5]):
                logger.debug("[search_recipes] 加权后 第%d条: id=%s score=%s", i + 1, rid, scores.get(rid))
            seen_names = set()
            above, below = [], []
            for rid in ordered_ids:
                sim = scores[rid]
                if sim < min_sim:
                    below.append((rid, sim))
                    continue
                # 从主集合取完整信息（稍后批量 get）
                above.append((rid, sim))
            # 批量从主集合取 metadata，构建 recipe 列表
            need_ids = [r[0] for r in above] + [r[0] for r in below]
            need_ids = need_ids[: max(n_results * 2, 50)]
            if not need_ids:
                return []
            get_result = primary.get(ids=need_ids, include=["metadatas"])
            id_to_meta = dict(zip(get_result["ids"], get_result.get("metadatas") or []))
            recipes = []
            for rid, sim in above + below:
                if rid not in id_to_meta:
                    continue
                metadata = id_to_meta[rid]
                raw = _parse_raw_json(metadata)
                structured = _extract_structured_fields_from_raw(raw)
                name = raw.get("name") or metadata.get("name") or "未知"
                if dedupe_by_name and name in seen_names:
                    continue
                if dedupe_by_name:
                    seen_names.add(name)
                recipes.append({
                    "id": rid,
                    "name": name,
                    "description": raw.get("description") or metadata.get("description", ""),
                    "category": raw.get("category") or metadata.get("category"),
                    "difficulty": _coerce_optional_int(raw.get("difficulty")),
                    **structured,
                    "similarity": round(sim, 4),
                })
                if len(recipes) >= n_results:
                    break
            query_clean = (query or "").strip().lower()
            if query_clean:
                def _name_rank(r):
                    nm = (r.get("name") or "").lower()
                    match = query_clean in nm or nm in query_clean or query_clean == nm
                    return (0 if match else 1, -(r.get("similarity") or 0))
                recipes.sort(key=_name_rank)
            return recipes[:n_results]
        except Exception as e:
            logger.error("搜索菜谱失败: %s", e)
            return []

    def search_recipes_by_names(
        self,
        dish_names: List[str],
        avoid_keywords: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        根据具体菜名精确查询菜谱。
        
        Args:
            dish_names: 具体菜名列表，如 ["西红柿炒鸡蛋", "宫保鸡丁"]
            avoid_keywords: 忌口关键词列表
            
        Returns:
            匹配的菜谱列表
        """
        if not dish_names:
            return []
        
        avoid = [k.strip().lower() for k in (avoid_keywords or []) if k and str(k).strip()]
        primary = self.get_collection()
        all_recipes = primary.get(include=["metadatas"])
        
        matched = []
        seen_names = set()
        seen_ids = set()
        
        ids_list = all_recipes.get("ids", [])
        metadatas_list = all_recipes.get("metadatas", [])
        
        for recipe_id, metadata in zip(ids_list, metadatas_list):
            raw = _parse_raw_json(metadata)
            name = raw.get("name") or metadata.get("name", "")
            if not name:
                continue
            
            name_lower = name.lower()
            # 检查是否匹配任何菜名（支持部分匹配）
            matched_name = None
            for dish_name in dish_names:
                dish_lower = dish_name.lower().strip()
                # 精确匹配或包含匹配
                if dish_lower == name_lower or dish_lower in name_lower or name_lower in dish_lower:
                    matched_name = dish_name
                    break
            
            if not matched_name:
                continue
            
            # 去重（按ID和名称）
            if recipe_id in seen_ids or name_lower in seen_names:
                continue
            seen_ids.add(recipe_id)
            seen_names.add(name_lower)
            
            # 检查忌口
            if avoid:
                desc = (raw.get("description") or metadata.get("description", "") or "").lower()
                ing_list = raw.get("ingredients") or []
                ing_parts = []
                for it in ing_list:
                    if isinstance(it, dict):
                        ing_parts.append((it.get("text_quantity") or it.get("name") or ""))
                    else:
                        ing_parts.append(str(it))
                ing_text = " ".join(ing_parts).lower()
                combined = name_lower + " " + desc + " " + ing_text
                if any(kw in combined for kw in avoid):
                    continue
            
            structured = _extract_structured_fields_from_raw(raw)
            matched.append({
                "id": recipe_id,
                "name": name,
                "description": raw.get("description") or metadata.get("description", ""),
                "category": raw.get("category") or metadata.get("category"),
                "difficulty": _coerce_optional_int(raw.get("difficulty")),
                **structured,
                "similarity": 1.0,  # 精确匹配，相似度设为1.0
            })
        
        return matched

    def _is_soup_category(self, recipe: Dict) -> bool:
        cat = (recipe.get("category") or "").strip()
        return cat == _CATEGORY_SOUP_CONgee

    def _is_meat_category(self, recipe: Dict) -> bool:
        cat = (recipe.get("category") or "").strip()
        return cat in CATEGORIES_MEAT

    def _is_vegetarian_category(self, recipe: Dict) -> bool:
        cat = (recipe.get("category") or "").strip()
        return cat in CATEGORIES_VEGETARIAN

    def _avoid_filter(self, recipe: Dict, avoid_keywords: List[str]) -> bool:
        if not avoid_keywords:
            return False
        name = (recipe.get("name") or "").lower()
        desc = (recipe.get("description") or "").lower()
        ing_list = recipe.get("ingredients") or []
        ing_parts = []
        for it in ing_list:
            if isinstance(it, dict):
                ing_parts.append((it.get("text_quantity") or it.get("name") or ""))
            else:
                ing_parts.append(str(it))
        ing_text = " ".join(ing_parts).lower()
        combined = name + " " + desc + " " + ing_text
        return any(kw in combined for kw in avoid_keywords)

    def _normalize_dish_name(self, name: str) -> str:
        """规范化菜名：去尾「的做法」、小写、去首尾空格，用于精确匹配比较。"""
        s = (name or "").strip().lower()
        if s.endswith("的做法"):
            s = s[:-3].strip()
        return s

    def _is_exact_name_match(self, recipe_name: str, user_input: str) -> bool:
        """是否名称完全一致：仅当规范化后两者相等才视为精确匹配（红烧 ≠ 红烧鱼）。"""
        a = self._normalize_dish_name(recipe_name)
        b = self._normalize_dish_name(user_input)
        return bool(a and b and a == b)

    def _select_best_match(self, matches: List[Dict], dish_name: str) -> Optional[Dict]:
        """从候选中选一条，优先名称完全一致；用于精确匹配阶段时调用方应先按 _is_exact_name_match 过滤。"""
        if not matches:
            return None
        dish_clean = self._normalize_dish_name(dish_name)
        for r in matches:
            name = self._normalize_dish_name(r.get("name") or "")
            if name == dish_clean:
                return r
        return matches[0]

    def _build_dish_query(self, query: str, vague_preferences: Optional[List[str]]) -> str:
        parts = []
        if vague_preferences:
            parts.extend(vague_preferences)
        if query:
            parts.append(query)
        if not parts:
            return "家常菜"
        return " ".join(parts) + " 热菜"

    def _fetch_dish_candidates(
        self,
        query: str,
        n_needed: int,
        min_similarity: Optional[float],
        seen_ids: set,
        seen_names: set,
        avoid_keywords: List[str],
    ) -> List[Dict]:
        fetch_n = min(n_needed * 6, 50)
        candidates = self.search_recipes(
            query=query,
            n_results=fetch_n,
            min_similarity=min_similarity,
            dedupe_by_name=True,
        )
        out = []
        for r in candidates:
            rid = r.get("id")
            name = (r.get("name") or "").lower()
            if not rid or rid in seen_ids or name in seen_names:
                continue
            if self._is_soup_category(r) or self._avoid_filter(r, avoid_keywords):
                continue
            out.append(r)
        return out

    def _fetch_soup_candidates(
        self,
        vague_preferences: Optional[List[str]],
        n_needed: int,
        min_similarity: Optional[float],
        seen_ids: set,
        seen_names: set,
        avoid_keywords: List[str],
    ) -> List[Dict]:
        soup_query = " ".join(vague_preferences) if vague_preferences else ""
        soup_query = (soup_query + " 汤 粥").strip() or "汤 粥"
        fetch_n = max(n_needed * 4, 20)
        candidates = self.search_recipes(
            query=soup_query,
            n_results=fetch_n,
            min_similarity=min_similarity,
            dedupe_by_name=True,
        )
        out = []
        for r in candidates:
            rid = r.get("id")
            name = (r.get("name") or "").lower()
            if not rid or rid in seen_ids or name in seen_names:
                continue
            if not self._is_soup_category(r) or self._avoid_filter(r, avoid_keywords):
                continue
            out.append(r)
        return out

    def _add_if_not_seen(
        self,
        recipe: Dict,
        selected: List[Dict],
        seen_ids: set,
        seen_names: set,
    ) -> bool:
        rid = recipe.get("id")
        rname = (recipe.get("name") or "").lower()
        if rid in seen_ids or rname in seen_names:
            return False
        seen_ids.add(rid)
        seen_names.add(rname)
        selected.append(recipe)
        return True

    def _select_balanced_dishes(
        self,
        candidates: List[Dict],
        n_needed: int,
        seen_ids: set,
        seen_names: set,
    ) -> List[Dict]:
        meat = [c for c in candidates if self._is_meat_category(c)]
        veg = [c for c in candidates if self._is_vegetarian_category(c)]
        other = [c for c in candidates if c not in meat and c not in veg]
        need_meat = (n_needed + 1) // 2
        need_veg = n_needed - need_meat
        selected = []
        for r in meat:
            if need_meat <= 0:
                break
            if self._add_if_not_seen(r, selected, seen_ids, seen_names):
                need_meat -= 1
        for r in veg:
            if need_veg <= 0:
                break
            if self._add_if_not_seen(r, selected, seen_ids, seen_names):
                need_veg -= 1
        if len(selected) < n_needed:
            for r in other + meat + veg:
                if len(selected) >= n_needed:
                    break
                self._add_if_not_seen(r, selected, seen_ids, seen_names)
        return selected

    def search_recipes_with_context(
        self,
        query: str,
        dish_n: int = 3,
        soup_n: int = 0,
        avoid_keywords: Optional[List[str]] = None,
        min_similarity: Optional[float] = None,
        specific_dishes: Optional[List[str]] = None,
        vague_preferences: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        基于上下文的菜谱搜索（优化版）：精确匹配 → 按需补足菜（荤素均衡）→ 补足汤 → 返回。
        """
        start_time = time.time()
        avoid_keywords = [k.strip().lower() for k in (avoid_keywords or []) if k and str(k).strip()]
        seen_ids: set = set()
        seen_names: set = set()
        exact_dishes: List[Dict] = []
        exact_soups: List[Dict] = []

        # 1. 精确匹配阶段：仅接受名称 100% 完全一致（规范化后相等），如宫保鸡丁=宫保鸡丁，红烧≠红烧鱼
        if specific_dishes:
            for dish_name in specific_dishes:
                dish_clean = (dish_name or "").strip()
                if not dish_clean or self._normalize_dish_name(dish_clean) in seen_names:
                    continue
                matches = self.search_recipes_by_names(
                    dish_names=[dish_name],
                    avoid_keywords=avoid_keywords,
                )
                if not matches:
                    logger.debug("未精确匹配到: %s", dish_name)
                    continue
                exact_only = [r for r in matches if self._is_exact_name_match(r.get("name") or "", dish_clean)]
                if not exact_only:
                    logger.debug("未精确匹配到（需名称完全一致）: %s", dish_name)
                    continue
                recipe = self._select_best_match(exact_only, dish_name)
                if not recipe:
                    continue
                rid = recipe.get("id")
                rname = self._normalize_dish_name(recipe.get("name") or "")
                if rid in seen_ids or rname in seen_names:
                    continue
                seen_ids.add(rid)
                seen_names.add(rname)
                if self._is_soup_category(recipe):
                    exact_soups.append(recipe)
                    logger.info("精确匹配汤品: %s", recipe.get("name"))
                else:
                    exact_dishes.append(recipe)
                    logger.info("精确匹配菜品: %s", recipe.get("name"))

        # 2. 计算剩余需求
        remaining_dish_n = max(0, dish_n - len(exact_dishes))
        remaining_soup_n = max(0, soup_n - len(exact_soups))
        logger.info(
            "需求: 菜%d/%d, 汤%d/%d | 精确匹配: 菜%d, 汤%d",
            len(exact_dishes), dish_n, len(exact_soups), soup_n,
            len(exact_dishes), len(exact_soups),
        )

        # 3. 补足菜品（多取一些形成候选池，供 LLM 均衡挑选）
        dishes = list(exact_dishes)
        pool_dish_n = max(remaining_dish_n * 2, 8)
        if remaining_dish_n > 0:
            semantic_query = self._build_dish_query(query, vague_preferences)
            dish_candidates = self._fetch_dish_candidates(
                query=semantic_query,
                n_needed=pool_dish_n,
                min_similarity=min_similarity,
                seen_ids=seen_ids,
                seen_names=seen_names,
                avoid_keywords=avoid_keywords,
            )
            selected = self._select_balanced_dishes(
                candidates=dish_candidates,
                n_needed=pool_dish_n,
                seen_ids=seen_ids,
                seen_names=seen_names,
            )
            dishes.extend(selected)

        # 4. 补足汤品（多取一些形成候选池）
        soups = list(exact_soups)
        pool_soup_n = max(remaining_soup_n * 2, 6)
        if remaining_soup_n > 0:
            soup_candidates = self._fetch_soup_candidates(
                vague_preferences=vague_preferences,
                n_needed=pool_soup_n,
                min_similarity=min_similarity,
                seen_ids=seen_ids,
                seen_names=seen_names,
                avoid_keywords=avoid_keywords,
            )
            for r in soup_candidates:
                self._add_if_not_seen(r, soups, seen_ids, seen_names)

        # 5. 按荤/素/汤拆成三个列表返回，供 LLM 分类型均衡挑选
        dishes_meat = [r for r in dishes if self._is_meat_category(r)]
        dishes_veg = [r for r in dishes if self._is_vegetarian_category(r)]
        dishes_other = [r for r in dishes if r not in dishes_meat and r not in dishes_veg]
        result = {
            "dishes_meat": dishes_meat,
            "dishes_veg": dishes_veg,
            "soups": soups,
        }
        if dishes_other:
            result["dishes_veg"] = result["dishes_veg"] + dishes_other
        logger.info(
            "搜索完成: 荤%d 素%d 汤%d, 耗时%.2fms",
            len(result["dishes_meat"]), len(result["dishes_veg"]), len(result["soups"]),
            (time.time() - start_time) * 1000,
        )
        return result

    def get_recipe_by_id(self, recipe_id: str) -> Optional[Dict]:
        """
        根据ID获取菜谱
        
        Args:
            recipe_id: 菜谱ID
            
        Returns:
            菜谱信息或None
        """
        try:
            collection = self.get_collection()
            
            result = collection.get(ids=[recipe_id])
            
            if result.get("metadatas") and result["metadatas"]:
                metadata = result["metadatas"][0]
                raw = _parse_raw_json(metadata)
                structured = _extract_structured_fields_from_raw(raw)
                return {
                    "id": recipe_id,
                    "name": raw.get("name") or metadata.get("name", "未知"),
                    "description": raw.get("description") or metadata.get("description", ""),
                    "category": raw.get("category") or metadata.get("category"),
                    "difficulty": _coerce_optional_int(raw.get("difficulty")),
                    **structured,
                }
            
            return None
            
        except Exception as e:
            logger.error("获取菜谱失败: %s", e)
            return None
    
    def create_recipe(self, recipe_id: str, recipe_data: Dict) -> bool:
        """
        创建新菜谱
        
        Args:
            recipe_id: 菜谱ID
            recipe_data: 菜谱数据，包含name、description、main_ingredients等字段
            
        Returns:
            是否创建成功
        """
        try:
            import json as _json
            # 优先使用调用方传入的 raw；否则用字段拼一个 raw（不做格式化/编号/语义转换）
            raw = recipe_data.get("raw") if isinstance(recipe_data.get("raw"), dict) else {
                "id": recipe_id,
                "name": recipe_data.get("name"),
                "description": recipe_data.get("description"),
                "source_path": recipe_data.get("source_path"),
                "image_path": recipe_data.get("image_path"),
                "category": recipe_data.get("category"),
                "servings": recipe_data.get("servings"),
                "difficulty": recipe_data.get("difficulty"),
                "ingredients": recipe_data.get("ingredients") or [],
                "steps": recipe_data.get("steps") or [],
                "additional_notes": recipe_data.get("additional_notes") or [],
            }
            raw_json = _json.dumps(raw, ensure_ascii=False)

            doc_recipe = {
                "name": raw.get("name") or recipe_data.get("name"),
                "description": raw.get("description") or recipe_data.get("description"),
                "category": raw.get("category") or recipe_data.get("category"),
                "ingredients": raw.get("ingredients") or [],
                "steps": raw.get("steps") or [],
            }
            document_full = build_recipe_document_for_embedding(doc_recipe)
            document_title = build_recipe_document_title(doc_recipe)
            document_ingredients = build_recipe_document_ingredients(doc_recipe)
            metadata = {"raw_json": raw_json}

            primary = self.get_collection()
            primary.add(documents=[document_full], metadatas=[metadata], ids=[recipe_id])
            self._get_titles_collection().add(documents=[document_title], metadatas=[{"recipe_id": recipe_id}], ids=[recipe_id])
            self._get_ingredients_collection().add(documents=[document_ingredients], metadatas=[{"recipe_id": recipe_id}], ids=[recipe_id])
            return True
        except Exception as e:
            logger.error("创建菜谱失败: %s", e)
            return False
    
    def update_recipe(self, recipe_id: str, recipe_data: Dict) -> bool:
        """
        更新现有菜谱
        
        Args:
            recipe_id: 菜谱ID
            recipe_data: 菜谱数据，包含name、description、main_ingredients等字段
            
        Returns:
            是否更新成功
        """
        try:
            existing = self.get_recipe_by_id(recipe_id)
            if not existing:
                return False
            import json as _json
            raw = recipe_data.get("raw") if isinstance(recipe_data.get("raw"), dict) else {
                "id": recipe_id,
                "name": recipe_data.get("name"),
                "description": recipe_data.get("description"),
                "source_path": recipe_data.get("source_path"),
                "image_path": recipe_data.get("image_path"),
                "category": recipe_data.get("category"),
                "servings": recipe_data.get("servings"),
                "difficulty": recipe_data.get("difficulty"),
                "ingredients": recipe_data.get("ingredients") or [],
                "steps": recipe_data.get("steps") or [],
                "additional_notes": recipe_data.get("additional_notes") or [],
            }
            raw_json = _json.dumps(raw, ensure_ascii=False)

            doc_recipe = {
                "name": raw.get("name") or recipe_data.get("name"),
                "description": raw.get("description") or recipe_data.get("description"),
                "category": raw.get("category") or recipe_data.get("category"),
                "ingredients": raw.get("ingredients") or [],
                "steps": raw.get("steps") or [],
            }
            document_full = build_recipe_document_for_embedding(doc_recipe)
            document_title = build_recipe_document_title(doc_recipe)
            document_ingredients = build_recipe_document_ingredients(doc_recipe)
            metadata = {"raw_json": raw_json}

            self.get_collection().update(documents=[document_full], metadatas=[metadata], ids=[recipe_id])
            self._get_titles_collection().update(documents=[document_title], metadatas=[{"recipe_id": recipe_id}], ids=[recipe_id])
            self._get_ingredients_collection().update(documents=[document_ingredients], metadatas=[{"recipe_id": recipe_id}], ids=[recipe_id])
            return True
        except Exception as e:
            logger.error("更新菜谱失败: %s", e)
            return False
    
    def delete_recipe(self, recipe_id: str) -> bool:
        """
        删除菜谱
        
        Args:
            recipe_id: 菜谱ID
            
        Returns:
            是否删除成功
        """
        try:
            collection = self.get_collection()
            
            existing = self.get_recipe_by_id(recipe_id)
            if not existing:
                return False
            self.get_collection().delete(ids=[recipe_id])
            self._get_titles_collection().delete(ids=[recipe_id])
            self._get_ingredients_collection().delete(ids=[recipe_id])
            return True
        except Exception as e:
            logger.error("删除菜谱失败: %s", e)
            return False
    
    def list_recipes(self, limit: int = 100, offset: int = 0, q: str = "") -> Dict:
        """
        列出菜谱（支持分页与搜索）
        
        Args:
            limit: 返回数量限制
            offset: 偏移量
            q: 搜索关键字（语义检索）；为空则按插入顺序返回
            
        Returns:
            {"recipes": List[Dict], "total": int}
        """
        try:
            collection = self.get_collection()
            total_in_collection = collection.count()
            offset = max(0, int(offset or 0))
            limit = max(1, int(limit or 1))

            # 搜索模式：标题/食材/完整 混合搜索加权，再分页
            if q and str(q).strip():
                query = str(q).strip()
                if total_in_collection == 0:
                    return {"recipes": [], "total": 0}
                query_n = min(total_in_collection, max(200, offset + limit + 50))
                title_res = self._get_titles_collection().query(query_texts=[query], n_results=query_n, include=["distances"])
                ing_res = self._get_ingredients_collection().query(query_texts=[query], n_results=query_n, include=["distances"])
                full_res = collection.query(query_texts=[query], n_results=query_n, include=["distances"])
                title_sim: Dict[str, float] = {}
                ing_sim: Dict[str, float] = {}
                full_sim: Dict[str, float] = {}
                title_ids = title_res.get("ids", [[]])[0] or []
                title_dists = title_res.get("distances", [[]])[0] or []
                ing_ids = ing_res.get("ids", [[]])[0] or []
                ing_dists = ing_res.get("distances", [[]])[0] or []
                full_ids = full_res.get("ids", [[]])[0] or []
                full_dists = full_res.get("distances", [[]])[0] or []
                for rid, d in zip(title_ids, title_dists):
                    title_sim[rid] = 1 - float(d)
                for rid, d in zip(ing_ids, ing_dists):
                    ing_sim[rid] = 1 - float(d)
                for rid, d in zip(full_ids, full_dists):
                    full_sim[rid] = 1 - float(d)
                logger.debug("[list_recipes] q=%r 各通道数量: title=%s ing=%s full=%s", query, len(title_sim), len(ing_sim), len(full_sim))
                for i in range(min(3, len(title_ids))):
                    d = float(title_dists[i]) if i < len(title_dists) else None
                    rid = title_ids[i] if i < len(title_ids) else None
                    logger.debug("[list_recipes] title 第%d条: id=%s distance=%s -> sim=%s", i + 1, rid, d, title_sim.get(rid) if rid else None)

                def _weighted_similarity(rid: str) -> float:
                    s = 0.0
                    w = 0.0
                    if rid in title_sim:
                        s += _WEIGHT_TITLE * title_sim[rid]
                        w += _WEIGHT_TITLE
                    if rid in ing_sim:
                        s += _WEIGHT_INGREDIENTS * ing_sim[rid]
                        w += _WEIGHT_INGREDIENTS
                    if rid in full_sim:
                        s += _WEIGHT_FULL * full_sim[rid]
                        w += _WEIGHT_FULL
                    return (s / w) if w > 0 else 0.0

                all_ids = set(title_sim.keys()) | set(ing_sim.keys()) | set(full_sim.keys())
                scores = {rid: _weighted_similarity(rid) for rid in all_ids}
                ordered_ids = sorted(scores.keys(), key=lambda x: -scores[x])
                total_matched = len(ordered_ids)
                page_ids = ordered_ids[offset : offset + limit]
                for i, rid in enumerate(page_ids[:5]):
                    logger.debug("[list_recipes] 本页第%d条: id=%s similarity=%s", i + 1, rid, round(scores.get(rid, 0), 4))
                if not page_ids:
                    return {"recipes": [], "total": total_matched}
                get_result = collection.get(ids=page_ids, include=["metadatas"])
                id_to_meta = dict(zip(get_result["ids"], get_result.get("metadatas") or []))
                recipes = []
                for rid in page_ids:
                    metadata = id_to_meta.get(rid)
                    if not metadata:
                        continue
                    raw = _parse_raw_json(metadata)
                    structured = _extract_structured_fields_from_raw(raw)
                    # 加权融合后的 score，作为 similarity 返回（放在最后避免被 **structured 覆盖）
                    sim = round(scores.get(rid, 0), 4)
                    recipes.append({
                        "id": rid,
                        "name": raw.get("name") or metadata.get("name", "未知"),
                        "description": raw.get("description") or metadata.get("description", ""),
                        "category": raw.get("category") or metadata.get("category"),
                        "difficulty": _coerce_optional_int(raw.get("difficulty")),
                        **structured,
                        "similarity": sim,
                    })
                query_clean = query.strip().lower()
                if query_clean:
                    def _list_name_rank(r):
                        name = (r.get("name") or "").lower()
                        match = query_clean in name or name in query_clean or query_clean == name
                        return (0 if match else 1, -(r.get("similarity") or 0))
                    recipes.sort(key=_list_name_rank)
                return {"recipes": recipes, "total": total_matched}
            
            # 非搜索：取全量后分页切片（Chroma get 不支持 offset 的情况下）
            results = collection.get()
            
            # 处理结果
            recipes = []
            if results.get("metadatas"):
                for i, metadata in enumerate(results["metadatas"]):
                    raw = _parse_raw_json(metadata)
                    structured = _extract_structured_fields_from_raw(raw)
                    recipe = {
                        "id": results["ids"][i],
                        "name": raw.get("name") or metadata.get("name", "未知"),
                        "description": raw.get("description") or metadata.get("description", ""),
                        "category": raw.get("category") or metadata.get("category"),
                        "difficulty": _coerce_optional_int(raw.get("difficulty")),
                        **structured,
                    }
                    recipes.append(recipe)
            
            total = len(recipes)
            recipes = recipes[offset : offset + limit]
            return {"recipes": recipes, "total": total}
        except Exception as e:
            logger.error("获取菜谱列表失败: %s", e)
            return {"recipes": [], "total": 0}

# 创建全局向量数据库服务实例
vector_db_service = VectorDBService()

# 便捷函数
def get_vector_db_service():
    """获取向量数据库服务实例"""
    return vector_db_service

def get_recipe_by_id(recipe_id: str) -> Optional[Dict]:
    """便捷获取函数"""
    return vector_db_service.get_recipe_by_id(recipe_id)

def create_recipe(recipe_id: str, recipe_data: Dict) -> bool:
    """便捷创建菜谱函数"""
    return vector_db_service.create_recipe(recipe_id, recipe_data)

def update_recipe(recipe_id: str, recipe_data: Dict) -> bool:
    """便捷更新菜谱函数"""
    return vector_db_service.update_recipe(recipe_id, recipe_data)

def delete_recipe(recipe_id: str) -> bool:
    """便捷删除菜谱函数"""
    return vector_db_service.delete_recipe(recipe_id)

def list_recipes(limit: int = 100, offset: int = 0, q: str = "") -> Dict:
    """便捷列出菜谱函数（分页 + 搜索）"""
    return vector_db_service.list_recipes(limit=limit, offset=offset, q=q)
