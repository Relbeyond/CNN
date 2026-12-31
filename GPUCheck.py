import torch

print(f"PyTorch 版本: {torch.__version__}")

# 1. 检查 PyTorch 是否支持 GPU (CUDA 是否可用)
cuda_available = torch.cuda.is_available()
print(f"CUDA 是否可用: {cuda_available}")

# 2. 如果支持，进一步查看 GPU 的详细信息
if cuda_available:
    # 获取 GPU 数量
    gpu_count = torch.cuda.device_count()
    print(f"可用 GPU 数量: {gpu_count}")
    
    # 获取当前使用的 GPU 索引 (默认是 0)
    current_device = torch.cuda.current_device()
    print(f"当前 GPU 索引: {current_device}")
    
    # 获取 GPU 的名称
    gpu_name = torch.cuda.get_device_name(current_device)
    print(f"GPU 名称: {gpu_name}")
    
    # 获取 GPU 的算力版本
    capability = torch.cuda.get_device_capability(current_device) 
    print(f"GPU 算力版本: {capability}")
else:
    print("未检测到可用的 GPU。")
