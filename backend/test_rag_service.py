#!/usr/bin/env python3
"""
测试RAG服务
"""
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.rag_service import get_rag_service, generate_rag_response

async def test_rag_service():
    """测试RAG服务"""
    print("=== 测试RAG服务 ===")
    
    try:
        # 获取RAG服务实例
        rag_service = get_rag_service()
        print("✅ RAG服务初始化成功")
        
        # 测试1: 获取统计信息
        stats = rag_service.get_retrieval_stats()
        print(f"✅ 统计信息: {stats}")
        
        # 测试2: 生成RAG响应
        print("\n=== 测试RAG响应生成 ===")
        test_queries = [
            "我想吃川菜，有什么推荐吗？",
            "如何做宫保鸡丁？",
            "清淡的菜谱推荐"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{'-' * 60}")
            print(f"测试 {i}: {query}")
            print('-' * 60)
            
            # 直接调用异步方法
            result = await rag_service.generate_response(
                user_query=query,
                n_results=3,
                temperature=0.7,
                max_tokens=1000
            )
            
            # 打印结果
            print(f"状态: {result.get('status')}")
            print(f"模型: {result.get('model')}")
            print(f"检索到的文档数: {len(result.get('retrieval_info', {}).get('documents', []))}")
            print(f"\n响应:")
            print(result.get('response', ''))
            
            if result.get('status') == 'error':
                print(f"错误: {result.get('error')}")
        
        print("\n=== 测试完成 ===")
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    import asyncio
    asyncio.run(test_rag_service())
