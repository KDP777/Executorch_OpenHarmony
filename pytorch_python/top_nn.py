import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from CNN_Net import CNN
import matplotlib.pyplot as plt
import numpy as np

# 基本参数设置
batch_size=64;
epochs = 10;

transform = transforms.Compose([
    transforms.ToTensor(), #将图像转化为Tensor
    transforms.Normalize((0.1307,),(0.3081,)) #MNIST数据集均值与标准差
]); #数据预处理设置

#设置随机种子
torch.manual_seed(42);

#设置运行的设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu");
print(f"使用设备:{device}");

# 加载MINIST数据集
train_dataset = datasets.MNIST(
    root='/mnt/ext1/workshop/DataSets',
    train=True,
    download=True,
    transform=transform
);

test_dataset = datasets.MNIST(
    root='/mnt/ext1/workshop/DataSets',
    train=False,
    download=True,
    transform=transform
);

train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True);
test_loader = DataLoader(test_dataset,batch_size=batch_size,shuffle=False);

data_test = train_dataset[0][0].numpy();
print(data_test);
print(data_test.dtype)
data_test.tofile('input_tensor1.bin');
exit();

# 创建网络模型,并部署到device上
model = CNN().to(device);

# 网络训练(Training)
criterion = nn.CrossEntropyLoss(); # 损失函数 Loss Function
optimizer = optim.Adam(model.parameters(), lr=0.001); # 优化器 optimizer

def train(model, device, train_loader, optimizer, epoch): #单次epoch的网络训练
    model.train();
    train_loss = 0;
    correct = 0;
    total = 0;

    for batch_idx, (data,target) in enumerate(train_loader):
        data,target = data.to(device), target.to(device);
        optimizer.zero_grad();
        output = model(data);
        loss = criterion(output,target);criterion
        loss.backward();
        optimizer.step();

        train_loss += loss.item();
        _,predicted = output.max(1);
        total += target.size(0);
        correct += predicted.eq(target).sum().item();

        if batch_idx % 100 == 0:
            print(f'Train Epoch: {epoch} [{(batch_idx+1)*len(data)}/{len(train_loader.dataset)}]'
            f'({100. * batch_idx / len(train_loader):.0f}%)]\tLoss: {loss.item():.6f}');

    accuracy = 100. * correct/total;
    avg_loss = train_loss/len(train_dataset);
    print(f'训练集: 平均损失:{avg_loss:.4f},准确率:{correct}/{total} ({accuracy:.2f}%)\n');

    
    return avg_loss,accuracy

# 网络测试(Testing)
def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    accuracy = 100. * correct / total
    avg_loss = test_loss / len(test_loader)
    print(f'测试集: 平均损失: {avg_loss:.4f}, 准确率: {correct}/{total} ({accuracy:.2f}%)\n')
    
    return avg_loss, accuracy


# 模型训练并检验
train_losses,train_accuracies = [],[];
test_losses,test_accuracies = [],[];

for epoch in range(1,epochs+1):
    train_loss, train_acc = train(model,device,train_loader,optimizer,epoch);
    test_loss,test_acc = test(model,device,test_loader);

# 保存训练好的模型
torch.save(model.state_dict(),'CNN_params.pth');