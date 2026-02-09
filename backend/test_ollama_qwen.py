#!/usr/bin/env python3
"""
测试本地 Ollama qwen2.5:7b 模型连接
用于诊断 502 Bad Gateway 等问题
"""
import sys
import os
import json
import requests
from openai import OpenAI
import httpx

# 配置
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_URL = "http://localhost:11434/api"
MODEL_NAME = "qwen2.5:7b"

def test_ollama_api():
    """测试 Ollama 原生 API"""
    print("=" * 60)
    print("测试 1: Ollama 原生 API (/api/tags)")
    print("=" * 60)
    try:
        resp = requests.get(f"{OLLAMA_API_URL}/tags", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("models", [])
            model_names = [m.get("name") for m in models]
            print(f"✅ 成功 | 可用模型: {model_names}")
            if MODEL_NAME in model_names:
                print(f"✅ 模型 {MODEL_NAME} 已安装")
            else:
                print(f"⚠️  模型 {MODEL_NAME} 未找到，可用模型: {model_names}")
            return True
        else:
            print(f"❌ 失败 | HTTP {resp.status_code}: {resp.text[:200]}")
            return False
    except Exception as e:
        print(f"❌ 失败 | {type(e).__name__}: {e}")
        return False

def test_ollama_chat_api():
    """测试 Ollama 原生聊天 API"""
    print("\n" + "=" * 60)
    print("测试 2: Ollama 原生聊天 API (/api/chat)")
    print("=" * 60)
    try:
        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "你好"}],
            "stream": False
        }
        resp = requests.post(f"{OLLAMA_API_URL}/chat", json=payload, timeout=30)
        if resp.status_code == 200:
            result = resp.json()
            content = result.get("message", {}).get("content", "")
            print(f"✅ 成功 | 响应: {content[:100]}...")
            return True
        else:
            print(f"❌ 失败 | HTTP {resp.status_code}: {resp.text[:200]}")
            return False
    except Exception as e:
        print(f"❌ 失败 | {type(e).__name__}: {e}")
        return False

def test_openai_compatible_api():
    """测试 OpenAI 兼容 API"""
    print("\n" + "=" * 60)
    print("测试 3: OpenAI 兼容 API (/v1/models)")
    print("=" * 60)
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/models", timeout=5)
        if resp.status_code == 200:
            models = resp.json().get("data", [])
            model_ids = [m.get("id") for m in models]
            print(f"✅ 成功 | 可用模型: {model_ids}")
            if MODEL_NAME in model_ids:
                print(f"✅ 模型 {MODEL_NAME} 在兼容 API 中可用")
            else:
                print(f"⚠️  模型 {MODEL_NAME} 未找到")
            return True
        else:
            print(f"❌ 失败 | HTTP {resp.status_code}: {resp.text[:200]}")
            return False
    except Exception as e:
        print(f"❌ 失败 | {type(e).__name__}: {e}")
        return False

def test_openai_sdk():
    """测试使用 OpenAI SDK 调用"""
    print("\n" + "=" * 60)
    print("测试 4: OpenAI SDK (/v1/chat/completions)")
    print("=" * 60)
    try:
        http_client = httpx.Client(timeout=httpx.Timeout(30.0))
        client = OpenAI(
            api_key="ollama",
            base_url=OLLAMA_BASE_URL,
            http_client=http_client,
            max_retries=0,
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "你好，请用中文回复"}],
            max_tokens=20,
            temperature=0.7,
        )
        content = resp.choices[0].message.content
        print(f"✅ 成功 | 响应: {content}")
        return True
    except Exception as e:
        err_msg = str(e)
        err_type = type(e).__name__
        print(f"❌ 失败 | {err_type}: {err_msg}")
        if "502" in err_msg or "Bad Gateway" in err_msg:
            print("\n💡 诊断建议:")
            print(f"   1. 执行 'ollama pull {MODEL_NAME}' 确保模型已加载")
            print(f"   2. 执行 'ollama list' 确认模型存在")
            print(f"   3. 重启 Ollama: pkill ollama && ollama serve")
        elif "Connection" in err_msg or "refused" in err_msg.lower():
            print("\n💡 诊断建议:")
            print("   1. 确认 Ollama 服务正在运行: ollama serve")
            print(f"   2. 检查端口 11434 是否被占用: lsof -ti tcp:11434")
        return False

def test_app_like_call():
    """测试类似应用中的实际调用方式（带 system message，复杂 prompt）"""
    print("\n" + "=" * 60)
    print("测试 5: 应用场景模拟（带 system message）")
    print("=" * 60)
    try:
        http_client = httpx.Client(timeout=httpx.Timeout(30.0))
        client = OpenAI(
            api_key="ollama",
            base_url=OLLAMA_BASE_URL,
            http_client=http_client,
            max_retries=0,
        )
        # 模拟 RAG 服务中的调用方式
        messages = [
            {
                "role": "system",
                "content": "你是一位专业的美食顾问。你必须且仅使用简体中文回复。"
            },
            {
                "role": "user",
                "content": "从用户消息中提取以下信息，只输出用户在本条消息中明确提到的字段的 JSON。\n用户消息：3个人吃饭，不要辣的"
            }
        ]
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.1,
            max_tokens=400,
        )
        content = resp.choices[0].message.content
        print(f"✅ 成功 | 响应: {content[:150]}...")
        return True
    except Exception as e:
        err_msg = str(e)
        err_type = type(e).__name__
        print(f"❌ 失败 | {err_type}: {err_msg}")
        if "502" in err_msg or "Bad Gateway" in err_msg:
            print("\n💡 诊断建议:")
            print(f"   1. 执行 'ollama pull {MODEL_NAME}' 确保模型已加载")
            print(f"   2. 执行 'ollama list' 确认模型存在")
            print(f"   3. 重启 Ollama: pkill ollama && ollama serve")
        return False

def test_concurrent_calls():
    """测试连续多次调用（模拟并发场景）"""
    print("\n" + "=" * 60)
    print("测试 6: 连续多次调用（模拟并发）")
    print("=" * 60)
    try:
        http_client = httpx.Client(timeout=httpx.Timeout(30.0))
        client = OpenAI(
            api_key="ollama",
            base_url=OLLAMA_BASE_URL,
            http_client=http_client,
            max_retries=0,
        )
        success_count = 0
        for i in range(3):
            try:
                resp = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[{"role": "user", "content": f"测试消息 {i+1}"}],
                    max_tokens=20,
                )
                success_count += 1
                print(f"  调用 {i+1}/3: ✅ 成功")
            except Exception as e:
                print(f"  调用 {i+1}/3: ❌ 失败 - {type(e).__name__}: {str(e)[:100]}")
        if success_count == 3:
            print(f"✅ 所有连续调用成功")
            return True
        else:
            print(f"⚠️  部分调用失败 ({success_count}/3)")
            return False
    except Exception as e:
        print(f"❌ 失败 | {type(e).__name__}: {str(e)}")
        return False

def main():
    print(f"\n🔍 测试 Ollama 连接 | 模型: {MODEL_NAME} | 地址: {OLLAMA_BASE_URL}\n")
    
    results = []
    results.append(("原生 API (/api/tags)", test_ollama_api()))
    results.append(("原生聊天 API (/api/chat)", test_ollama_chat_api()))
    results.append(("OpenAI 兼容 API (/v1/models)", test_openai_compatible_api()))
    results.append(("OpenAI SDK (/v1/chat/completions)", test_openai_sdk()))
    results.append(("应用场景模拟（带 system message）", test_app_like_call()))
    results.append(("连续多次调用（模拟并发）", test_concurrent_calls()))
    
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    for name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"{status} | {name}")
    
    all_passed = all(r[1] for r in results)
    if all_passed:
        print("\n🎉 所有测试通过！Ollama 连接正常。")
        print("\n💡 如果应用中仍出现 502 错误，可能原因：")
        print("   1. 应用启动时模型尚未完全加载（首次调用需要加载时间）")
        print("   2. 应用中的超时设置过短")
        print("   3. 应用代码中的错误处理逻辑问题")
        print("   4. 检查应用日志中的具体错误信息")
        return 0
    else:
        print("\n⚠️  部分测试失败，请检查上述诊断建议。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
