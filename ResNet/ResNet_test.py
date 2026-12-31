import torch
from torchvision import transforms,datasets
from torch.utils.data import DataLoader
from ResNet import ResNet18, BasicBlock
from ResNet_train import DATA_DIR, MODEL_PATH


# 准备数据集

def load_Data():

    transform = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),])

    test_data =  datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=transform)
    test_dataloader  = DataLoader(test_data, batch_size=128, shuffle=False)

    return  test_dataloader, test_data

def test_model(model, test_dataloader):
    assert torch.cuda.is_available(), "当前环境未检测到可用的 GPU,程序已终止。请确保在 GPU 环境下运行。" # 检查是否有可用的 GPU
    device = torch.device("cuda")
    model = model.to(device)         

    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True)) # 加载训练好的模型参数
    
    correct_count = 0
    model.eval()
    with torch.no_grad():
        for imgs, targets in test_dataloader:
            imgs, targets = imgs.to(device), targets.to(device)

            outputs = model(imgs) #前向传播
            correct_count += (outputs.argmax(1) == targets).sum() # 计算预测正确的个数

        acc = correct_count / len(test_dataloader.dataset)      # 正确率=正确的个数/总个数
        print("模型在测试集上的正确率为：{}".format(acc))

    return acc.item() # 返回测试集上的正确率


if __name__ == '__main__':

    test_dataloader, test_data = load_Data()
    print("测试数据集的长度为：{}".format(len(test_data)))   

    test_model(ResNet18(BasicBlock), test_dataloader)
