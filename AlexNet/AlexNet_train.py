import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import time
from AlexNet import AlexNet
from torchvision import transforms,datasets
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent # 获取当前文件的父目录的父目录，即项目根目录
DATA_DIR = ROOT / "dataset"           # 数据集目录
MODEL_PATH = ROOT / "AlexNet_best.pth"  # 模型保存路径


# 准备数据集
def load_Data(batch_size):
    transform = transforms.Compose([transforms.Resize(size=227),transforms.ToTensor(),])

    train_data = datasets.FashionMNIST(root=DATA_DIR, train=True,  download=True, transform=transform)
    # 划分训练集和验证集
    train_data, val_data = random_split(train_data,[0.8, 0.2],
    generator=torch.Generator().manual_seed(42) # 设置随机种子，保证每次划分的结果相同
)


    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True,num_workers=0)
    val_dataloader  = DataLoader(val_data,  batch_size=batch_size, shuffle=False,num_workers=0)

    return train_dataloader, val_dataloader, train_data, val_data

def plot(train_acc_history, val_acc_history, train_loss_history, val_loss_history):
    """并排绘制训练集和测试集每轮的准确率与每轮按样本平均的loss。"""
    epoch_count = len(train_acc_history)
    if not (epoch_count > 0 and epoch_count == len(val_acc_history)
            == len(train_loss_history) == len(val_loss_history)):
        raise ValueError("四组绘图数据必须非空，并且轮数相同")
    epochs = range(1, epoch_count + 1)
    fig, (acc_ax, loss_ax) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, train_values, val_values, ylabel in (
        (acc_ax, train_acc_history, val_acc_history, "Accuracy"),
        (loss_ax, train_loss_history, val_loss_history, "Mean loss"),
    ):
        # 移除了 marker="o" 和 marker="s"，只保留折线
        ax.plot(epochs, train_values, label="Training")
        ax.plot(epochs, val_values, label="Validation")
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    acc_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.tight_layout()
    plt.show()
    return fig




def train(model,train_dataloader, val_dataloader, epoch_num):
    assert torch.cuda.is_available(), "当前环境未检测到可用的 GPU,程序已终止。请确保在 GPU 环境下运行。" # 检查是否有可用的 GPU
    device = torch.device("cuda")

    model = model.to(device)                                   # 创建网络
    loss_fn = nn.CrossEntropyLoss().to(device)                   # 创建损失函数，loss_fn = nn.CrossEntropyLoss() 默认对当前批次的样本损失取平均 下面的train_loss就是64个数据的平均loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)   # 创建优化器 更新w，b

    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=3)# 学习率调整

    best_acc = 0.0 # 新增：记录最佳准确率
    train_acc_history, val_acc_history, train_loss_history, val_loss_history = [], [],[], [] # 记录每轮训练集和验证集的准确率和loss
    for epoch in range(epoch_num):
        print("------第{}轮训练开始------".format(epoch + 1))
        start_time = time.time() # 记录每轮开始时间

        train_correct_count = 0       # 记录训练正确的个数
        val_correct_count = 0         # 记录预测正确的个数

        train_step = 0                # 记录训练次数

        train_loss_sum = 0.0          # 记录训练集的loss总和
        val_loss_sum = 0.0            # 记录验证集的loss总和
       
        #test_step=0
        
        # 训练
        model.train()
        for imgs, targets in train_dataloader: # data是一个batch_size=64 的数据，48000个数据被分成了750个batch，每个batch有64个数据
            imgs, targets = imgs.to(device), targets.to(device)

            outputs = model(imgs)                   # 前向传播 得到预测值
            loss = loss_fn(outputs, targets)  # 计算损失  64个数据loss相加的平均值 衡量预测值与真实值的差距 

            optimizer.zero_grad()                   # 梯度清零，
            loss.backward()                         # 反向传播，    自动微分，计算梯度，更新参数的时候需要用
            optimizer.step()                        # 更新参数      w新 = w旧 - 学习率 × 梯度 

            train_correct_count += (outputs.argmax(1) == targets).sum() # 累加预测正确的个数
            train_loss_sum += loss.item() * targets.size(0)             # 计算训练集的loss总和，loss.item()是64个数据的平均loss，乘以targets.size(0)就是64个数据的loss总和
            
            train_step += 1
            if train_step % 100 == 0:
                print("训练次数：{}, Loss: {:.4f}".format(train_step, loss.item()))
        
        train_acc = train_correct_count / len(train_dataloader.dataset)      # 正确率=正确的个数/总个数

        # 测试
        model.eval()
        with torch.no_grad():
            for imgs, targets in val_dataloader:
                imgs, targets = imgs.to(device), targets.to(device)
                
                outputs = model(imgs) # 前向传播 得到预测值
                loss = loss_fn(outputs, targets) # 计算损失 衡量预测值与真实值的差距

                # 每个训练 batch 内
                val_loss_sum += loss.item() * targets.size(0)
                val_correct_count += (outputs.argmax(1) == targets).sum() # 计算预测正确的个数
                #val_step+=1
                #print("测试次数：{}, Loss: {}".format(val_step, loss.item()))

        val_acc = val_correct_count / len(val_dataloader.dataset)      # 正确率=正确的个数/总个数

        train_acc_history.append(train_acc.item())
        val_acc_history.append(val_acc.item())

        train_loss_history.append(train_loss_sum / len(train_dataloader.dataset))
        val_loss_history.append(val_loss_sum / len(val_dataloader.dataset))

        print("\n本轮训练集平均Loss:{:.2f}".format(train_loss_sum / len(train_dataloader.dataset)))
        print("本轮验证集平均Loss:{:.2f}".format(val_loss_sum / len(val_dataloader.dataset)))

        print("\n本轮训练集上的准确率:{:.2f}".format(train_acc.item()))
        print("本轮验证集上的准确率:{:.2f}".format(val_acc.item()))


        # scheduler.step(acc) # 根据准确率调整学习率
        # 判断是否是最优，是则保存
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH) # 保存模型参数
            print(f"当前最佳 acc = {best_acc:.4f}，已保存 AlexNet_best.pth")

        end_time = time.time()
        print("第{}轮训练时间：{:.2f} s\n\n".format(epoch + 1, end_time - start_time))

        
    return train_acc_history, val_acc_history, train_loss_history, val_loss_history



if __name__ == "__main__":
    train_dataloader, val_dataloader, train_data, val_data = load_Data(batch_size=128)

    print("训练数据集的长度为：{}".format(len(train_data)))
    print("验证数据集的长度为：{}".format(len(val_data)))
   
    train_acc, val_acc, train_loss, val_loss = train(AlexNet(), train_dataloader, val_dataloader, 20) # 训练50轮
    
    plot(train_acc, val_acc, train_loss, val_loss) # 绘制训练集和验证集的准确率和loss曲线

    # # 获得一个batch的数据
    # for step, (Data, Label) in enumerate(train_dataloader):
    #     print(step, Data.shape, Label.shape) # 0 torch.Size([64, 1, 28, 28]) torch.Size([64])
    #     break

    # batch_x = Data.squeeze().numpy() # torch.Size([64,1,28, 28]) -> (1, 28, 28)
    # batch_y = Label.numpy() # torch.Size([64]) -> (64,)
    # class_label = train_data.classes # 训练集的标签
    # print(class_label)
    # plt.figure(figsize=(12, 5))
    # for ii in np.arange(len(batch_y)):
    #     plt.subplot(4, 16, ii + 1)
    #     plt.imshow(batch_x[ii, :, :], cmap=plt.cm.gray)
    #     plt.title(class_label[batch_y[ii]], size=10)
    #     plt.axis("off")
    #     plt.subplots_adjust(wspace=0.05)
    # plt.show()


