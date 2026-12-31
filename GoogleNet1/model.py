import torch
from torch import nn
from torchsummary import summary



class Inception(nn.Module):
    def __init__(self, in_channels, c1, c2, c3, c4):
        super(Inception, self).__init__()
        self.ReLU = nn.ReLU()

        # 路线1. 单1x1卷积层
        self.branch1 = nn.Conv2d(in_channels, out_channels=c1, kernel_size=1)
        # 路线2. 1x1卷积层后接3x3卷积层
        self.branch2 = nn.Conv2d(in_channels, out_channels=c2[0], kernel_size=1)
        self.branch2_2 = nn.Conv2d(c2[0], out_channels=c2[1], kernel_size=3, padding=1)
        # 路线3. 1x1卷积层后接5x5卷积层
        self.branch3 = nn.Conv2d(in_channels, out_channels=c3[0], kernel_size=1)
        self.branch3_2 = nn.Conv2d(c3[0], out_channels=c3[1], kernel_size=5, padding=2)
        # 路线4. 3x3最大池化层后接1x1卷积层
        self.branch4 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.branch4_2 = nn.Conv2d(in_channels, out_channels=c4, kernel_size=1)


    def forward(self, x):
        # 路线1
        branch1 = self.ReLU(self.branch1(x))
        # 路线2
        branch2 = self.ReLU(self.branch2(x))
        branch2 = self.ReLU(self.branch2_2(branch2))
        # 路线3
        branch3 = self.ReLU(self.branch3(x))
        branch3 = self.ReLU(self.branch3_2(branch3))
        # 路线4
        branch4 = self.branch4(x)
        branch4 = self.ReLU(self.branch4_2(branch4))

        # 将四条路线的输出结果在通道维度上连结起来
        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, dim=1)  # 沿着通道维度连结


class GoogLeNet(nn.Module):
    def __init__(self, Inception):
        super(GoogLeNet, self).__init__()

        self.block1 = nn.Sequential(
            # 第一层卷积层
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.block2 = nn.Sequential(
            # 第二层卷积层
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block3 = nn.Sequential(
            # Inception模块
            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (144, 288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.block5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),
            Inception(832, 384, (192, 384), (48, 128), 128),
            nn.AdaptiveAvgPool2d((1, 1)), # 全局平均池化层

            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(1024, 2)  # 全连接层，输出类别数为10
        )

        # 初始化网络参数
        for m in self.modules(): 
            if (isinstance(m, nn.Conv2d)): # 如果是卷积层
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') # 使用He初始化方法
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            elif (isinstance(m, nn.Linear)):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        return x

# if __name__ == "__main__":
#     assert torch.cuda.is_available(), "当前环境未检测到可用的 GPU,程序已终止。请确保在 GPU 环境下运行。" # 检查是否有可用的 GPU
#     device = torch.device("cuda")
#     model = GoogLeNet(Inception).to(device)
#     summary(model, (3, 224, 224)) 
