#!/usr/bin/env python3
"""
RAG 服务与相关工具的最小 smoke test。
不依赖 Ollama 运行：仅校验导入与单例获取；可选地调用 LLM（需本机 ollama serve）。
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_imports_and_singletons():
    """校验服务与工具类可导入且 get_* 单例可用。"""
    from app.services.rag_service import get_rag_service, RAGService
    from app.services.preference_analyzer import get_preference_analyzer, PreferenceAnalyzer
    from app.services.preference_enhancer import get_preference_enhancer, PreferenceEnhancer
    from app.services.llm_utils import extract_json_from_response

    rag = get_rag_service()
    assert rag is not None
    assert isinstance(rag, RAGService)

    analyzer = get_preference_analyzer()
    assert analyzer is not None
    assert isinstance(analyzer, PreferenceAnalyzer)

    enhancer = get_preference_enhancer()
    assert enhancer is not None
    assert isinstance(enhancer, PreferenceEnhancer)

    # llm_utils
    assert extract_json_from_response('{"a":1}') == {"a": 1}
    assert extract_json_from_response('text {"b":2} tail') == {"b": 2}
    assert extract_json_from_response("") is None
    assert extract_json_from_response("no json") is None

    print("✅ 导入与单例检查通过")


if __name__ == "__main__":
    test_imports_and_singletons()
    print("RAG 相关 smoke test 完成")
