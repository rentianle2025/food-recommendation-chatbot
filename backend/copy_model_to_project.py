#!/usr/bin/env python3
"""
将 Hugging Face 模型从 ~/.cache 复制到项目目录 backend/models/
"""
import os
import shutil
import sys

def copy_model_to_project(model_name: str):
    """
    将模型从 ~/.cache/huggingface/hub 复制到项目目录
    
    Args:
        model_name: 模型名称，如 "BAAI/bge-small-zh-v1.5"
    """
    # 源路径：~/.cache/huggingface/hub
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_cache_name = model_name.replace("/", "--")
    source_base = os.path.join(cache_dir, f"models--{model_cache_name}")
    
    # 目标路径：backend/models/<model_name>
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target_dir = os.path.join(script_dir, "models", model_cache_name)
    
    if not os.path.exists(source_base):
        print(f"❌ 源模型不存在: {source_base}")
        print(f"   请先下载模型: python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('{model_name}')\"")
        return False
    
    # 查找实际的模型目录（在 snapshots 下）
    snapshots_dir = os.path.join(source_base, "snapshots")
    if not os.path.exists(snapshots_dir):
        print(f"❌ 未找到 snapshots 目录: {snapshots_dir}")
        return False
    
    snapshots = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
    if not snapshots:
        print(f"❌ 未找到快照目录")
        return False
    
    source_model_path = os.path.join(snapshots_dir, snapshots[0])
    
    print(f"📦 复制模型: {model_name}")
    print(f"   源路径: {source_model_path}")
    print(f"   目标路径: {target_dir}")
    
    # 创建目标目录
    os.makedirs(target_dir, exist_ok=True)
    
    # 复制文件
    try:
        if os.path.exists(target_dir):
            if os.listdir(target_dir):
                response = input(f"目标目录已存在且不为空，是否覆盖？(y/N): ")
                if response.lower() != 'y':
                    print("❌ 取消复制")
                    return False
                shutil.rmtree(target_dir)
            else:
                # 目录存在但为空，直接删除
                os.rmdir(target_dir)
        
        # 使用 dirs_exist_ok 参数（Python 3.8+）
        shutil.copytree(source_model_path, target_dir, dirs_exist_ok=True)
        
        # 验证复制结果
        required_files = ["modules.json", "config.json"]
        missing_files = []
        for file in required_files:
            if not os.path.exists(os.path.join(target_dir, file)):
                missing_files.append(file)
        
        if missing_files:
            print(f"⚠️  警告：缺少文件: {missing_files}")
        else:
            print(f"✅ 模型复制成功！")
            print(f"   模型已保存到: {target_dir}")
            print(f"   现在可以从项目目录加载模型，不再依赖 ~/.cache")
            return True
            
    except Exception as e:
        print(f"❌ 复制失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    if len(sys.argv) < 2:
        print("用法: python copy_model_to_project.py <model_name>")
        print("示例: python copy_model_to_project.py BAAI/bge-small-zh-v1.5")
        sys.exit(1)
    
    model_name = sys.argv[1]
    success = copy_model_to_project(model_name)
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
