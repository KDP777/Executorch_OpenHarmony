import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from CNN_Net import CNN

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import to_edge_transform_and_lower
from torch.export import Dim, export

import numpy as np

# 创建模型
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu');
model = CNN(); 

# 载入参数
model.load_state_dict(torch.load('./CNN_params.pth'));
model = model.eval(); #模型导出必须使用eval()模式

# 测试载入模型
test_data_ = np.fromfile('./input_tensor1.bin',dtype=np.float32);
test_data = test_data_.reshape((1,1,28,28));
test_tensor = torch.from_numpy(test_data);
output = model(test_tensor);
predicted = output.max(1);
print(output);
print(predicted);

# 导出模型为pte模式
sample_inputs = (torch.randn(1, 1, 28, 28),);

et_program = to_edge_transform_and_lower(
    export(model, sample_inputs)
).to_executorch()

with open("CNN_TestModel.pte", "wb") as f:
    f.write(et_program.buffer)
