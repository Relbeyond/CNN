# 用 PyTorch 从零搭建卷积神经网络

从一张 28×28 的灰度服饰图片开始，手写 LeNet、AlexNet、VGG16、GoogLeNet 和 ResNet18，再把同一套训练流程用到猫狗识别和水稻品种分类。

本项目面向有 Python 基础、第一次训练图像分类模型的读者。每个模型都有独立的网络定义和训练脚本，方便对照阅读。网络按教学任务调整了输入通道、分类器等结构，不是原论文的完整复现。

[第一次运行](#第一次运行lenet) · [模型与脚本](#模型与脚本) · [数据集下载与准备](docs/datasets.md)

## 第一次运行：LeNet

**运行条件：** 当前训练、测试和预测脚本要求可用的 NVIDIA CUDA GPU，不会自动切换到 CPU。下载仓库后，在包含 [GPUCheck.py](GPUCheck.py) 的项目根目录打开终端。以下命令均从这里执行。

### 1. 准备环境

已有独立 Python 环境可以跳过这一步。使用 Conda 的示例：

```bash
conda create -n cnn python=3.11 -y
conda activate cnn
```

先在 [PyTorch 安装向导](https://pytorch.org/get-started/locally/) 中选择系统、Pip、Python 和适合显卡驱动的 CUDA 版本，在当前环境执行页面生成的安装命令。然后运行：

```bash
python -m pip install -r requirements.txt
python GPUCheck.py
```

确认终端显示「CUDA 是否可用: True」和显卡名称。若显示 False，先检查当前 Python 环境、显卡驱动和 PyTorch 是否为 CUDA 版。[依赖清单](requirements.txt) 不锁定具体的 CUDA 构建。

### 2. 先看一次预测

仓库附带 [LeNet 示例权重](lenet_best.pth)。首次运行会联网下载 FashionMNIST，无需手动准备图片。只加载可信来源的权重。

```bash
python LeNet/LeNet_predict.py
```

观察终端里的预测类别和真实标签。这里抽取的是测试集样本，不是外部图片。想知道模型在整个测试集上表现如何，运行：

```bash
python LeNet/LeNet_test.py
```

### 3. 自己训练，再测试

先读 [网络结构](LeNet/LeNet.py)，再读 [训练循环](LeNet/LeNet_train.py)。训练脚本从官方训练集划出 20% 做验证，用验证准确率选择本次运行的最佳权重，最后用独立测试集评估。

**注意：** 重新训练会覆盖同名权重。若想保留初始结果，请先另存一份，尤其是仓库已跟踪的 LeNet 示例权重。

```bash
python LeNet/LeNet_train.py
python LeNet/LeNet_test.py
```

第一次练习可以把训练脚本末尾的 50 轮改成 1 轮，先跑通流程。试着回答：为什么每轮都看验证集，却不根据测试集准确率保存模型？

## 模型与脚本

点击训练脚本查看代码；运行时在脚本路径前加 `python`。前五个实验使用 FashionMNIST，后两个需要先按[数据集说明](docs/datasets.md)准备 RGB 图片。表中的权重名是训练输出，不代表仓库附带该文件。

| 网络与任务 | 重点 | 训练脚本 | 测试 / 预测 | 根目录权重 |
|---|---|---|---|---|
| [LeNet](LeNet/LeNet.py) | 卷积、池化与展平 | [LeNet/LeNet_train.py](LeNet/LeNet_train.py) | [测试](LeNet/LeNet_test.py) / [预测](LeNet/LeNet_predict.py) | `lenet_best.pth` |
| [AlexNet](AlexNet/AlexNet.py) | 步幅与特征图尺寸 | [AlexNet/AlexNet_train.py](AlexNet/AlexNet_train.py) | [测试](AlexNet/AlexNet_test.py) / [预测](AlexNet/AlexNet_predict.py) | `AlexNet_best.pth` |
| [VGG16](VGG/VGG16.py) | 堆叠 3×3 卷积 | [VGG/VGG16_train.py](VGG/VGG16_train.py) | 暂无独立脚本 | `VGG16_best.pth` |
| [GoogLeNet](GoogLeNet/GoogLeNet.py) | Inception 多分支拼接 | [GoogLeNet/GoogLeNet_train.py](GoogLeNet/GoogLeNet_train.py) | 暂无独立脚本 | `GoogLeNet_best.pth` |
| [ResNet18](ResNet/ResNet.py) | 残差连接 | [ResNet/ResNet_train.py](ResNet/ResNet_train.py) | [测试](ResNet/ResNet_test.py) / [预测](ResNet/ResNet_predict.py) | `ResNet18_best.pth` |
| [GoogLeNet · 猫狗](GoogleNet1/model.py) | RGB 二分类 | [GoogleNet1/dogcat_train.py](GoogleNet1/dogcat_train.py) | 暂无独立脚本 | `Dog_Cat_best.pth` |
| [ResNet18 · 水稻](RiceNet/Rice_ResNet.py) | 五分类与数据划分 | [RiceNet/Rice_train.py](RiceNet/Rice_train.py) | [测试](RiceNet/Rice_test.py) / [预测](RiceNet/Rice_predict.py) | `Rice_best.pth` |

**远程训练看不到图？** 没有图形桌面时，Matplotlib 可能无法弹窗。水稻训练脚本会在根目录保存 `Rice_training_curve.png`。其他脚本如需保存，可在 `plt.show()` 前调用 `fig.savefig(ROOT / "curve.png", dpi=150)`，为不同实验使用不同文件名。

## 许可

本项目原创代码采用 [MIT 许可证](LICENSE)。第三方数据集不随仓库分发，请遵守各来源的使用和引用要求。
