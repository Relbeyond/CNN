import torch
from torchvision import transforms,datasets
from torch.utils.data import DataLoader
from PIL import Image
from torch import nn
from AlexNet import AlexNet
from AlexNet_train import DATA_DIR, MODEL_PATH

# 准备数据集

def load_Data():

    transform = transforms.Compose([transforms.Resize(size=227),transforms.ToTensor(),])

    test_data =  datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=transform)
    test_dataloader  = DataLoader(test_data, batch_size=1, shuffle=True)

    return  test_dataloader, test_data

    
if __name__ == "__main__":
    assert torch.cuda.is_available(), "当前环境未检测到可用的 GPU,程序已终止。请确保在 GPU 环境下运行。" # 检查是否有可用的 GPU
    device = torch.device("cuda")

    model = AlexNet().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=False)) # 加载训练好的模型

    test_dataloader, test_data = load_Data()
    print("测试数据集的长度为：{}".format(len(test_data)))  



    model.eval() #设置模型为评估模式

    classes = test_data.classes # 获取标签名称
    with torch.no_grad(): #
        for i, (imgs, targets) in enumerate(test_dataloader):
            imgs = imgs.to(device)
        

    
            output= model(imgs) # 前向传播
            pre_lab = torch.argmax(output, dim=1)
            result= pre_lab.item()
            label = targets.item()

            print("预测结果为：{}，真实标签为：{}".format(classes[result], classes[label]))
            if i == 9:
                break
            
   


