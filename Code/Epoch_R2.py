import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置全局字体为Times New Roman, 12号
rcParams['font.family'] = ['Times New Roman', 'SimSun']
rcParams['font.size'] = 16
plt.rcParams['mathtext.fontset'] = 'stix' # 和Times new roman 最像
title_font = {'size': 16, 'color': 'k', 'family': ['Times New Roman', 'SimSun']}

# 读取 Excel 文件
df = pd.read_excel('/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/Epoch_R2_FD.xlsx')

num_epochs = df.iloc[:, 0]
r2_columns = df.columns[1:]

plt.figure(figsize=(6, 4.8), dpi=100)

#绘制曲线
plt.plot(num_epochs, df['LRT'], '--', linewidth=1.5, label=r'LSTM: $R^2_t$')
plt.plot(num_epochs, df['LRV'], '-.', linewidth=1.5, label=r'LSTM: $R^2_v$')
plt.plot(num_epochs, df['GRT'], ':', linewidth=1.5, label=r'GRU: $R^2_t$')
plt.plot(num_epochs, df['GRV'], '-', linewidth=1.2, label=r'GRU: $R^2_v$')

# 设置坐标轴标签
plt.title(r'Epochs vs. R$^2$ (HF+BCP+BPP)', title_font, pad=8)
plt.xlabel('Epochs')
plt.ylabel('R$^2$')
plt.xlim(20, 120)
plt.ylim(0, 1.0)
plt.xticks(np.arange(20, 120.1, 20))
plt.yticks(np.arange(0, 1.01, 0.2))
plt.grid()
plt.tight_layout()
plt.legend(loc='lower left', prop={'size': 16}, handletextpad=0.5, framealpha=0.8)   # CNGT
# plt.legend(loc='lower left', labelspacing=0.1,
#            borderaxespad=0.5, prop={'size': 16}, handletextpad=0.5, framealpha=0.8)  # Yield
plt.savefig(f'/Users/luoluo/Documents/PyWorks/Figure/RE_HC.pdf', format='pdf', bbox_inches='tight')
plt.show()
