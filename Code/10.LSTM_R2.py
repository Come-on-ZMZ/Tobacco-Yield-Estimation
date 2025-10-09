# 寻找最优R2下 epoch值。
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score

# 随机种子
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed(42)

# 加载数据
data_22 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/stdFD22.xlsx")
data_23 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/std23T0.xlsx")

# 合并数据
data_23.columns = data_22.columns
data = pd.concat([data_22, data_23], ignore_index=True)

# 提取特征和标签
features = data.iloc[:, 4:].values
labels = data.iloc[:, 3].values  # 第2列氮、第3列烟碱、第4列产量

# 数据划分
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)

# 特征重塑
time_step = 3   # 时间步
input_num = 10  # 特征数
X_train_new = X_train.reshape(-1, time_step, input_num)
X_test_new = X_test.reshape(-1, time_step, input_num)

# 标签标准化
label_std = StandardScaler()
y_train_std = label_std.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_std = label_std.transform(y_test.reshape(-1, 1)).flatten()

# 张量转换
X_train_tensor = torch.tensor(X_train_new, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_std, dtype=torch.float32).view(-1, 1)
X_test_tensor = torch.tensor(X_test_new, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_std, dtype=torch.float32).view(-1, 1)

# 定义LSTM模型
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # 初始化隐藏层和细胞状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))
        # 取最后一个时间步的输出
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# 超参数
hidden_size = 32
num_layers = 2
output_size = 1
learning_rate = 0.001
batch_size = 12
max_epochs = 120  # 最大训练轮数

# 创建DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# 定义评估函数
def evaluate_model(model, X_tensor, y_tensor, label_std):
    model.eval()
    with torch.no_grad():
        outputs = model(X_tensor).numpy()
        targets = y_tensor.numpy()

    # 反标准化
    outputs_unstd = label_std.inverse_transform(outputs)
    targets_unstd = label_std.inverse_transform(targets)

    # 计算评估指标
    r2 = r2_score(targets_unstd, outputs_unstd)

    return {'r2': r2, 'targets': targets_unstd.flatten(), 'predictions': outputs_unstd.flatten()}

# 打印结果
def print_metrics(metrics, dataset_name):
    print(f'相关系数R2: {metrics["r2"]:.3f}')

# 训练和记录过程
results = []
train_metrics_list = []
test_metrics_list = []
epoch_candidates =  range(20, 121)

# 初始化模型和优化器
model = LSTMModel(input_num, hidden_size, num_layers, output_size)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(1, max_epochs + 1):
    model.train()
    epoch_loss = 0
    for batch_X, batch_y in train_loader:
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    if epoch in epoch_candidates:
        train_metrics = evaluate_model(model, X_train_tensor, y_train_tensor, label_std)
        test_metrics = evaluate_model(model, X_test_tensor, y_test_tensor, label_std)
        results.append({
            'num_epochs': epoch,
            'train_r2': train_metrics['r2'],
            'test_r2': test_metrics['r2']
        })

# 汇总结果
print("\n=== 各轮数的R2汇总 ===")
for r in results:
    print(f"num_epochs = {r['num_epochs']}", f"Train_R2 = {r['train_r2']:.3f}",
          f"Test_R2 = {r['test_r2']:.3f}", f"diff = {r['train_r2'] - r['test_r2']:.3f}")

# 打印R2最高对应的epoch
best_result = max(results, key=lambda x: x['test_r2'])
best_epochs = best_result['num_epochs']
print(f"\n最佳训练轮数: {best_epochs}, Train_R2 = {best_result['train_r2']:.3f}, Test_R2 = {best_result['test_r2']:.3f}, "
    f"diff={best_result['train_r2'] - best_result['test_r2']:.3f}")

df_results = pd.DataFrame(results)

# 导出到Excel
output_file = "/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/Epoch_R2_HCL.xlsx"
df_results.to_excel(output_file, index=False)

print(f"已将各轮训练集与测试集的R2结果导出至: {output_file}")