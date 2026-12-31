from torch import nn
from torchsummary import summary
import torch


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample = False, strides=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=strides, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if downsample:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=strides, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x # 残差连接

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet18(nn.Module):
    def __init__(self, BasicBlock):
        super(ResNet18, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = nn.Sequential(
            BasicBlock(64, 64, downsample = False, strides=1),
            BasicBlock(64, 64, downsample = False, strides=1))

        self.layer2 = nn.Sequential(
            BasicBlock(64, 128, downsample=True, strides=2),
            BasicBlock(128, 128, downsample=False, strides=1))

        self.layer3 = nn.Sequential(
            BasicBlock(128, 256, downsample=True, strides=2),
            BasicBlock(256, 256, downsample=False, strides=1))

        self.layer4 = nn.Sequential(
            BasicBlock(256, 512, downsample=True, strides=2),
            BasicBlock(512, 512, downsample=False, strides=1))
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # 自适应平均池化，输出为 1x1 的特征图
        self.fl = nn.Flatten()                      # 展平操作
        self.fc = nn.Linear(512, 10)                # 假设有10个类别

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.fl(x)
        x = self.fc(x)

        return x
    


        
# # 1. 恒等匹配：输入输出通道、尺寸一致，无 downsample
# class BasicBlockSame(nn.Module):
#     def __init__(self, in_channels,out_channels):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.relu = nn.ReLU()
#         self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
#         self.bn2 = nn.BatchNorm2d(out_channels)

#     def forward(self, x):
#         identity = x

#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = out + identity
#         out = self.relu(out)
#         return out

# # 2. 需要下采样：通道变化 / 尺寸变化，自带 downsample
# class BasicBlockDown(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=2):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
#         self.bn2 = nn.BatchNorm2d(out_channels)

#         # 自带分支对齐
#         self.downsample = nn.Sequential(
#             nn.Conv2d(in_channels, out_channels, 1, stride),
#             nn.BatchNorm2d(out_channels)
#         )

#     def forward(self, x):
#         identity = self.downsample(x)
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#         out = self.conv2(out)
#         out = self.bn2(out)
#         out = out + identity
#         out = self.relu(out)
#         return out


# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = ResNet18(BasicBlock).to(device) # 创建网络
# print(summary(model, (1, 224,224))) # 打印网络结构

