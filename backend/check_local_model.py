#!/usr/bin/env python3
"""
检查本地模型是否已下载并完整
"""
import os
import sys

def find_local_model_path(model_name: str):
    """查找本地缓存的模型路径"""
    cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
    model_cache_name = model_name.replace("/", "--")
    model_cache_base = os.path.join(cache_dir, f"models--{model_cache_name}")
    
    if not os.path.exists(model_cache_base):
        return None
    
    snapshots_dir = os.path.join(model_cache_base, "snapshots")
    if os.path.exists(snapshots_dir):
        snapshots = [d for d in os.listdir(snapshots_dir) if os.path.isdir(os.path.join(snapshots_dir, d))]
        if snapshots:
            model_path = os.path.join(snapshots_dir, snapshots[0])
            return model_path
    
    return None

def check_model_files_complete(model_path: str):
    """检查模型文件是否完整"""
    required_files = [
        "modules.json",
        "config.json",
    ]
    
    weight_files = [
        "pytorch_model.bin",
        "model.safetensors",
        "model.safetensors.index.json",
    ]
    
    print(f"\n检查模型文件完整性: {model_path}")
    print("=" * 60)
    
    # 检查必需文件
    all_required_exist = True
    for file in required_files:
        file_path = os.path.join(model_path, file)
        exists = os.path.exists(file_path)
        status = "✅" if exists else "❌"
        print(f"{status} {file}")
        if not exists:
            all_required_exist = False
    
    # 检查权重文件
    has_weight = False
    print("\n权重文件:")
    for weight_file in weight_files:
        file_path = os.path.join(model_path, weight_file)
        exists = os.path.exists(file_path)
        if exists:
            status = "✅"
            has_weight = True
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"{status} {weight_file} ({file_size:.2f} MB)")
        else:
            print(f"   {weight_file}")
    
    if not has_weight:
        print("❌ 未找到任何权重文件")
    
    is_complete = all_required_exist and has_weight
    print("\n" + "=" * 60)
    if is_complete:
        print("✅ 模型文件完整，可以使用本地路径加载")
        print(f"\n在 config.py 中设置:")
        print(f'EMBEDDING_MODEL: str = "{model_path}"')
    else:
        print("❌ 模型文件不完整，需要重新下载")
    
    return is_complete

def main():
    if len(sys.argv) < 2:
        print("用法: python check_local_model.py <model_name>")
        print("示例: python check_local_model.py BAAI/bge-small-zh-v1.5")
        sys.exit(1)
    
    model_name = sys.argv[1]
    print(f"检查模型: {model_name}")
    
    model_path = find_local_model_path(model_name)
    if not model_path:
        print(f"❌ 模型 {model_name} 未在本地缓存")
        print(f"\n缓存目录: ~/.cache/huggingface/hub/models--{model_name.replace('/', '--')}")
        print("\n建议:")
        print("1. 使用空字符串 EMBEDDING_MODEL = \"\" 使用 Chroma 默认（完全本地化）")
        print("2. 或者先下载模型: python -c \"from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')\"")
        sys.exit(1)
    
    print(f"✅ 找到本地缓存: {model_path}")
    check_model_files_complete(model_path)

if __name__ == "__main__":
    main()
