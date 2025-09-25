import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class CNN(nn.Module):
    def __init__(self): # 初始化并配置各层网络
        super(CNN, self).__init__();
        self.conv1 = nn.Conv2d(1,32,kernel_size=3,stride=1,padding=1);
        self.conv2 = nn.Conv2d(32,64,kernel_size=3,stride=1,padding=1);
        self.pool = nn.MaxPool2d(kernel_size=2,stride=2);
        self.dropout1 = nn.Dropout2d(0.25);
        self.dropout2 = nn.Dropout(0.5);
        self.fc1 = nn.Linear(64*14*14,128);
        self.fc2 = nn.Linear(128,10);

    def forward(self,x): # 搭建网络
        conv1_out = F.relu(self.conv1(x));
        # print(conv1_out.size());
        conv2_out = self.pool(F.relu(self.conv2(conv1_out)));
        # print(conv2_out.size());
        dropout1_out = self.dropout1(conv2_out);
        # print(dropout1_out.size());
        flatten_out = torch.flatten(dropout1_out,1);
        # print(flatten_out.size());
        Linear_out1 = F.relu(self.fc1(flatten_out));
        # print(Linear_out1.size());
        dropout2_out = self.dropout2(Linear_out1);
        # print(dropout2_out.size());
        Linear_out2 = self.fc2(dropout2_out);
        # print(Linear_out2.size());

        return F.log_softmax(Linear_out2,dim=1);