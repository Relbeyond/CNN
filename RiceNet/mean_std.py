from pathlib import Path
import numpy as np
import torch
from torch.utils.data import random_split
from torchvision import datasets, transforms

# 与训练脚本使用相同的划分和缩放，统计时不做标准化
folder_path = Path(__file__).resolve().parent.parent / "data" / "Rice_train" / "train"
dataset = datasets.ImageFolder(root=folder_path, transform=transforms.Resize((224, 224)))
train_data, _ = random_split(dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42))

# 初始化累积变量
total_pixels = 0
sum_normalized_pixel_values = np.zeros(3)  # 如果是RGB图像，需要三个通道的均值和方差

# 遍历训练集中的图片
for image, _ in train_data:
    image_array = np.array(image)

    # 归一化像素值到0-1之间
    normalized_image_array = image_array / 255.0

    # print(normalized_image_array.shape)
    # 累积归一化后的像素值和像素数量
    total_pixels += image_array.shape[0] * image_array.shape[1]
    sum_normalized_pixel_values += np.sum(normalized_image_array, axis=(0, 1))

# 计算均值和方差
mean = sum_normalized_pixel_values / total_pixels


sum_squared_diff = np.zeros(3)
for image, _ in train_data:
    image_array = np.array(image)
    # 归一化像素值到0-1之间
    normalized_image_array = image_array / 255.0
    # print(normalized_image_array.shape)
    # print(mean.shape)

    diff = (normalized_image_array - mean) ** 2
    sum_squared_diff += np.sum(diff, axis=(0, 1))

variance = sum_squared_diff / total_pixels
std = np.sqrt(variance)

print("Mean:", mean)             # 输出均值
print("Variance:", variance)     # 输出方差
print("Std:", std)               # 输出标准差
