"""
LLM 回复解析工具：从模型输出中抽取 JSON，供 rag_service、preference_enhancer 等复用。
"""
import json
import re
from typing import Optional, Dict, Any


def extract_json_from_response(content: str) -> Optional[Dict[str, Any]]:
    """
    从 LLM 返回的文本中提取第一个 JSON 对象。
    会去掉 markdown 代码块（```json ... ```），再取首尾 {} 之间的内容并解析。

    Args:
        content: 原始回复文本（可为 None 或空）

    Returns:
        解析后的字典；解析失败或没有 JSON 时返回 None
    """
    if not content or not isinstance(content, str):
        return None
    text = content.strip()
    if "```" in text:
        text = re.sub(r"```(?:json)?\s*", "", text).replace("```", "").strip()
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end <= start:
        return None
    raw = text[start : end + 1]
    # 去掉键值对末尾的多余逗号（LLM 常输出 trailing comma），避免 JSONDecodeError
    raw = re.sub(r",\s*}", "}", raw)
    raw = re.sub(r",\s*]", "]", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None
