import pandas as pd
from sklearn.preprocessing import StandardScaler

# 文件列表
# input_files = ['8_C1D-FD.xlsx', '8_C1D-CP.xlsx', '8_C1D-SP.xlsx', '8_C1D-NP.xlsx', '8_C1D-VP.xlsx',
#                '8_LSTM-FD.xlsx', '8_LSTM-SP.xlsx', '8_LSTM-NP.xlsx', '8_LSTM-VP.xlsx',
#                '6_FD2023.xlsx', '6_CP2023.xlsx', '7_SP2023.xlsx', '7_NP2023.xlsx', '7_VP2023.xlsx']
#

# output_files = ['stdCFD.xlsx', 'stdCP.xlsx', 'stdCSP.xlsx', 'stdCNP.xlsx','stdCVP.xlsx',
#                 'stdLFD.xlsx', 'stdLSP.xlsx', 'stdLNP.xlsx','stdLVP.xlsx',
#                 'std23FD.xlsx', 'std23CP.xlsx', 'std23SP.xlsx', 'std23NP.xlsx', 'std23VP.xlsx']


# input_files = ['8_VP_Only.xlsx', '8_NP_Only.xlsx', '7_Only_VP23.xlsx', '7_Only_NP23.xlsx']
#
# output_files = ['stdOnlyVP.xlsx', 'stdOnlyNP.xlsx', 'stdOnlyVP23.xlsx', 'stdOnlyNP23.xlsx']
# input_files = ['8_C1D-FD.xlsx', '6_FD2023.xlsx']
# output_files = ['stdCFD.xlsx','std23FD.xlsx']
input_files = ['6_FD2022.xlsx', '6_FD23T0.xlsx', '6_FD22T23.xlsx'] # 22年原始，23年补0，22年剔除T1
output_files = ['stdFD22.xlsx', 'std23T0.xlsx', 'stdFD22T23.xlsx']

def process(input_file, output_file, data_dir='/Users/luoluo/Documents/PyWorks/Yi_Pre/Data'):
    # 读取Excel文件
    df = pd.read_excel(f'{data_dir}/{input_file}')

    # 提取标签和特征
    label = df.iloc[:, :4]
    features = df.iloc[:, 4:]

    # 标准化特征
    scaler = StandardScaler()
    features_std = pd.DataFrame(scaler.fit_transform(features), columns=features.columns)

    # 合并标签和标准化后的特征
    df_std = pd.concat([label, features_std], axis=1)

    # 导出Excel文件
    df_std.to_excel(f'{data_dir}/{output_file}', index=False)

# 批处理
for in_file, out_file in zip(input_files, output_files):
    process(in_file, out_file)