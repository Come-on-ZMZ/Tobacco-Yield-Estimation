import numpy as np
import pandas as pd
# from scipy import optimize
# from sklearn import metrics
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_percentage_error, mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from matplotlib import rcParams

# 设置全局字体为Times New Roman, 12号
rcParams['font.family'] = ['Times New Roman','SimSun']
rcParams['font.size'] = 16
rcParams['mathtext.fontset'] = 'custom'
rcParams['mathtext.rm'] = 'Times New Roman'  # 普通字体
#rcParams['mathtext.it'] = 'Times New Roman:italic'  # 斜体字体
#rcParams['mathtext.bf'] = 'Times New Roman:bold'  # 粗体字体
title_font = {'size': 16, 'color': 'k', 'family': ['Times New Roman','SimSun']}  # 标题字体

# 加载数据
data_22 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/stdCFD.xlsx")
data_23 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/std23FD.xlsx")

# 两个文件列名不一致，将data_22的列名赋值给data_23
data_23.columns = data_22.columns

# 合并数据
data = pd.concat([data_22, data_23], ignore_index=True)
#print(data, data.shape)

# 提取特征和标签
features = data.iloc[:, 4:].values
labels = data.iloc[:, 3].values  # 第4列作为标签

# 数据划分 All: {0.3, 42}
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)
N_train, N_test = len(X_train), len(X_test)  # 提取样本数

# CNP.xlsx是BCP  CVP.xlsx是BPP
# 寻找最优参数建模 FD/HF/BCP/BPP: (20, 115)/(20, 109, 4)/(20, 93, 4)/(18, 39, 4)
rafr = RandomForestRegressor(random_state=20)
para = {"n_estimators": range(100, 120), "max_depth": [4]}  # 左闭右开
gscv = GridSearchCV(rafr, para, cv=5, scoring='r2')

rafr_model = gscv.fit(X_train, y_train)
y_train_pred = gscv.predict(X_train).ravel()  # ravel()将数据转为1维数组
y_test_pred = gscv.predict(X_test).ravel()

# 输出最优参数
print(gscv.best_score_, gscv.best_params_)

# 定义评估函数
def evaluate_model(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mse)
    return {'mse': mse, 'mape': mape, 'mae': mae, 'r2': r2, 'rmse': rmse,
            'targets': y_true.flatten(), 'predictions': y_pred.flatten()}

# 评估模型
train_metrics = evaluate_model(y_train, y_train_pred)
test_metrics = evaluate_model(y_test, y_test_pred)

# 打印结果
def print_metrics(metrics, dataset_name):
    print(f'\n{dataset_name}集评估指标:')
    print(f'均方误差MSE: {metrics["mse"]:.3f}')
    print(f'平均绝对百分比误差MAPE: {metrics["mape"]:.3f}%')
    print(f'平均绝对误差MAE: {metrics["mae"]:.3f}')
    print(f'相关系数R2: {metrics["r2"]:.3f}')
    print(f'均方根误差RMSE: {metrics["rmse"]:.3f}')


print_metrics(train_metrics, '训练')
print_metrics(test_metrics, '测试')

# 绘图
def plot(train_metrics, test_metrics, N_train, N_test):
    x1 = np.linspace(0.0, 6.0, 100)
    y1 = x1

    # 设置图像
    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=100)
    # 定义标题字体
    #ax.set_title(r'AE$_{\text{C1D}}$-RF (BCP+BPP)', title_font, pad=10)
    ax.plot(x1, y1, color='k', linewidth=1.2, linestyle='--')

    # 绘制散点图
    ax.scatter(train_metrics['targets'], train_metrics['predictions'], s=12, marker='^', label='训练集')
    ax.scatter(test_metrics['targets'], test_metrics['predictions'], color='red', s=12, marker='x', label='测试集')
    ax.grid()
    #ax.legend(loc='lower left', prop={'size': 15}, handletextpad=0.1, borderaxespad=0.2, framealpha=0.8)
    ax.legend(loc='lower left', prop={'size': 14}, borderaxespad=0.8, handletextpad=0.1,
               framealpha=0.8)  # 图例(位置，框大小，边距)

    # 设置坐标轴
    ax.set_xlim((0.0, 6.0))
    ax.set_ylim((0.0, 6.0))
    ax.set_xticks(np.arange(0.0, 6.01, step=1.0))
    ax.set_yticks(np.arange(0.0, 6.01, step=1.0))
    ax.set_xlabel("实测产量 (t/ha)")
    ax.set_ylabel("估测产量 (t/ha)")

    # 训练集
    ax.text(0.1, 5.55, r'R$^2_t$={:.2f}'.format(train_metrics['r2']))
    ax.text(1.1, 5.55, r'N$_t$=' + str(N_train))
    ax.text(0.1, 5.05, r'RMSE$_t$={:.2f}t/ha'.format(train_metrics['rmse']))
    # ax.text(0.1, 4.8, r'$MAE_t$={:.3f} t/ha'.format(train_metrics['mae']))
    ax.text(0.1, 4.55, r'MAPE$_t$={:.2f}%'.format(train_metrics['mape']))

    # 测试集
    ax.text(4.0, 1.2, r'R$^2_v$={:.2f}'.format(test_metrics['r2']))
    ax.text(5.0, 1.2, r'N$_v$=' + str(N_test))
    ax.text(4.0, 0.7, r'RMSE$_v$={:.2f}t/ha'.format(test_metrics['rmse']))
    # ax.text(4.4, 0.6, r'$MAE_v$={:.3f} t/ha'.format(test_metrics['mae']))
    ax.text(4.0, 0.2, r'MAPE$_v$={:.2f}%'.format(test_metrics['mape']))

    plt.tight_layout()
    plt.savefig('/Users/luoluo/Documents/PyWorks/Figure/CRF_FD.pdf', format='pdf', bbox_inches='tight')
    plt.show()

plot(train_metrics, test_metrics, N_train, N_test)
