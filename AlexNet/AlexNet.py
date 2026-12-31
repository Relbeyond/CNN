from torch import nn
from torchsummary import summary
import torch


class AlexNet(nn.Module): 
    def __init__(self):
        super(AlexNet, self).__init__()
        
        # 将特征提取部分（卷积、激活、池化）封装为序列
        self.module = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=96, kernel_size=11, stride=4),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            
            nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1),
            nn.ReLU(),
            
            nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1),
            nn.ReLU(),
            
            nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            # 将分类器部分（展平、全连接）封装为序列
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 10)
        )
        

    def forward(self, x):
        # 前向传播时只需按顺序调用两个序列模块即可
        x = self.module(x)
        return x


# # 定义网络
# class LeNet(nn.Module): 
#     def __init__(self):
#         super(LeNet, self).__init__()
#         self.Relu = nn.ReLU()
#         self.c1 = nn.Conv2d(in_channels=1,out_channels= 96, kernel_size=11, stride=4) 
#         self.s2 = nn.MaxPool2d(kernel_size=3, stride=2)
#         self.c3 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
#         self.s4 = nn.MaxPool2d(kernel_size=3,stride= 2)
#         self.c5 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
#         self.c6 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
#         self.c7 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
#         self.s8 = nn.MaxPool2d(kernel_size=3, stride=2)

#         self.flatten = nn.Flatten()
#         self.f9 = nn.Linear(256*6*6, 4096)
#         self.f10 = nn.Linear(4096, 4096)
#         self.f11 = nn.Linear(4096, 10)



#     def forward(self, x):
#         x = self.c1(x)
#         x = self.Relu(x)
#         x = self.s2(x)
#         x = self.c3(x)
#         x = self.Relu(x)
#         x = self.s4(x)
#         x = self.c5(x)
#         x = self.Relu(x)
#         x = self.c6(x)
#         x = self.Relu(x)
#         x = self.c7(x)
#         x = self.Relu(x)
#         x = self.s8(x)

#         x = self.flatten(x)

#         x = self.f9(x)
#         x = self.Relu(x)
#         x = self.f10(x)
#         x = self.Relu(x)
#         x = self.f11(x)

#         return  x

    
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = AlexNet().to(device) # 创建网络
# print(summary(model, (1, 227,227))) # 打印网络结构