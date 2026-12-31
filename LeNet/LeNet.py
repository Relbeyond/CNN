from torch import nn
from torchsummary import summary
import torch


# 定义网络
class LeNet(nn.Module): 
    def __init__(self):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.sigmoid = nn.Sigmoid()
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # 全连接层部分
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(400, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        
        
    def forward(self, x):
        # 第一层卷积 + 激活 + 池化
        x = self.conv1(x)
        x = self.sigmoid(x)
        x = self.pool1(x)
        # 第二层卷积 + 激活 + 池化
        x = self.conv2(x)
        x = self.sigmoid(x)
        x = self.pool2(x)
        # 展平
        x = self.flatten(x)
        # 全连接层 + 激活
        x = self.fc1(x)
        x = self.sigmoid(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        # 最后一层全连接输出
        x = self.fc3(x)
        return x

# # 定义网络
# class LeNet(nn.Module): 
#     def __init__(self):
#         super(LeNet, self).__init__()
#         self.model = nn.Sequential(
#             nn.Conv2d(1, 6, kernel_size=5, padding=2),
#             nn.Sigmoid(), # 激活函数
#             nn.AvgPool2d(kernel_size=2, stride=2),

#             nn.Conv2d(6, 16, kernel_size=5),
#             nn.Sigmoid(),
#             nn.AvgPool2d(kernel_size=2, stride=2),

#             nn.Flatten(),
#             nn.Linear(400, 120),
#             nn.Sigmoid(),
#             nn.Linear(120, 84),
#             nn.Sigmoid(),
#             nn.Linear(84, 10),
#         )

#     def forward(self, x):
#         x = self.model(x)
#         return x

    
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = LeNet().to(device) # 创建网络
# print(summary(model, (1, 28,28))) # 打印网络结构