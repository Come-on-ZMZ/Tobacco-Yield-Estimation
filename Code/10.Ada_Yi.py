import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_percentage_error, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from matplotlib import rcParams

# 设置全局字体
rcParams['font.family'] = ['Times New Roman','SimSun']
rcParams['font.size'] = 16
rcParams['mathtext.fontset'] = 'custom'
rcParams['mathtext.rm'] = 'Times New Roman'
title_font = {'size': 16, 'color': 'k', 'family': ['Times New Roman','SimSun']}

# 加载数据
data_22 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/stdCFD.xlsx")
data_23 = pd.read_excel("/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/std23FD.xlsx")
data_23.columns = data_22.columns
data = pd.concat([data_22, data_23], ignore_index=True)

# 提取特征和标签
features = data.iloc[:, 4:].values
labels = data.iloc[:, 3].values

# 数据划分
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)
N_train, N_test = len(X_train), len(X_test)

# 初始化 AdaBoost 回归器
adaboost = AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), random_state=20)

# 设置参数网格
para = {
    "n_estimators": range(20, 121, 10)
}

# 网格搜索
gscv = GridSearchCV(adaboost, para, cv=5, scoring='r2')
adaboost_model = gscv.fit(X_train, y_train)
y_train_pred = gscv.predict(X_train).ravel()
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

train_metrics = evaluate_model(y_train, y_train_pred)
test_metrics = evaluate_model(y_test, y_test_pred)

# 打印结果
def print_metrics(metrics, dataset_name):
    print('\n{dataset_name}集评估指标:')
    print('均方误差MSE: {metrics["mse"]:.3f}')
    print('平均绝对百分比误差MAPE: {metrics["mape"]:.3f}%')
    print('平均绝对误差MAE: {metrics["mae"]:.3f}')
    print('相关系数R2: {metrics["r2"]:.3f}')
    print('均方根误差RMSE: {metrics["rmse"]:.3f}')

print_metrics(train_metrics, '训练')
print_metrics(test_metrics, '测试')

# 绘图
def plot(train_metrics, test_metrics, N_train, N_test):
    x1 = np.linspace(0.0, 6.0, 100)
    y1 = x1

    # 定义线性拟合函数
    def f_linear(x, A, B):
        return A * x + B

    # # 训练集拟合直线
    # A1, B1 = optimize.curve_fit(f_linear, train_metrics['targets'], train_metrics['predictions'])[0]
    # y2 = f_linear(train_metrics['targets'], A1, B1)
    #
    # # 测试集拟合直线
    # C1, D1 = optimize.curve_fit(f_linear, test_metrics['targets'], test_metrics['predictions'])[0]
    # y3 = f_linear(test_metrics['targets'], C1, D1)

    # 设置图像
    fig, ax = plt.subplots(figsize=(6.0, 4.8), dpi=100)
    #ax.set_title(r'Padding-GRU (HF+BCP+BPP)', title_font, pad=10)
    ax.set_title(r'AE$_{\text{C1D}}$-AdaBoost (HF+BCP+BPP)', title_font, pad=10)
    ax.plot(x1, y1, color='k', linewidth=1.2, linestyle='--')

    # 绘制散点图
    color1 = np.array([22, 118, 177]) / 255  # 系统蓝
    color2 = np.array([240, 135, 68]) / 255  # 淡橘色
    ax.scatter(train_metrics['targets'], train_metrics['predictions'], s=12, marker='^', label='Train set')
    ax.scatter(test_metrics['targets'], test_metrics['predictions'], color='red', s=12, marker='x', label='Test set')
    # ax.plot(y_train, y2, color=color1, linewidth=1.2, linestyle='-')  # 拟合直线
    # ax.plot(y_test, y3, color=color2, linewidth=1.2, linestyle='-')
    ax.grid()
    #ax.legend(loc='lower left', prop={'size': 15}, handletextpad=0.1, borderaxespad=0.2, framealpha=0.8)
    ax.legend(loc='lower left', prop={'size': 14}, borderaxespad=0.5, handletextpad=0.1,
               framealpha=0.8)  # 图例(位置，框大小，边距)

    # 设置坐标轴
    ax.set_xlim((0.0, 6.0))
    ax.set_ylim((0.0, 6.0))
    ax.set_xticks(np.arange(0.0, 6.01, step=1.0))
    ax.set_yticks(np.arange(0.0, 6.01, step=1.0))
    ax.set_xlabel("Measured (t/ha)")
    ax.set_ylabel("Estimated (t/ha)")

    # 训练集
    ax.text(0.1, 5.55, r'$N_t$=' + str(N_train))
    ax.text(1.1, 5.55, r'$R^2_t$={:.3f}'.format(train_metrics['r2']))
    ax.text(0.1, 5.05, r'$RMSE_t$={:.3f} t/ha'.format(train_metrics['rmse']))
    # ax.text(0.1, 4.8, r'$MAE_t$={:.3f} t/ha'.format(train_metrics['mae']))
    ax.text(0.1, 4.55, r'$MAPE_t$={:.2f} %'.format(train_metrics['mape']))

    # 测试集
    ax.text(3.8, 1.2, r'$N_v$=' + str(N_test))
    ax.text(4.7, 1.2, r'$R^2_v$={:.3f}'.format(test_metrics['r2']))
    ax.text(3.8, 0.7, r'$RMSE_v$={:.3f} t/ha'.format(test_metrics['rmse']))
    # ax.text(4.4, 0.6, r'$MAE_v$={:.3f} t/ha'.format(test_metrics['mae']))
    ax.text(3.8, 0.2, r'$MAPE_v$={:.2f} %'.format(test_metrics['mape']))

    plt.tight_layout()
    plt.savefig('/Users/luoluo/Documents/PyWorks/Figure/C1D_Ada.pdf', format='pdf', bbox_inches='tight')
    plt.show()

plot(train_metrics, test_metrics, N_train, N_test)
