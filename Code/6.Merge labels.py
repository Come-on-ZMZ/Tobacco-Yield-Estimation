import pandas as pd

def process_data(feature_path, label_path, output_path, missing_id):
    # 特征数据
    data = pd.read_excel(feature_path)

    # 获取样本ID和时间
    unique_ids = data['ID'].unique()
    unique_times = sorted(data['Time'].unique())

    # 时间重命名为T1-T3
    time_labels = [f'T{i+1}' for i in range(len(unique_times))]

    # 特征命名
    feature_columns = data.columns[2:]  # 选特征列
    print(feature_columns)

    # 创建DataFrame，包含每个ID以及每个时间的特征
    new_data = pd.DataFrame(unique_ids, columns=['ID'])

    # 为每个时间点和每个特征添加新的列，使用原始特征名称
    for i, time in enumerate(unique_times):
        time_label = time_labels[i]
        for col in feature_columns:
            new_col_name = f'{time_label}_{col}'
            new_data[new_col_name] = None

        # 填充DataFrame
        for index, row in data.iterrows():
            time_index = unique_times.index(row['Time'])
            time_label = time_labels[time_index]
            for col in feature_columns:
                new_col_name = f'{time_label}_{col}'
                new_data.loc[new_data['ID'] == row['ID'], new_col_name] = row[col]

    # 缺失数据所在行
    missing_data = new_data[new_data['ID'].str.contains(missing_id)]
    new_data = new_data[~new_data['ID'].str.contains(missing_id)]

    # 将缺失数据放到末尾
    new_data = pd.concat([new_data, missing_data], ignore_index=True)

    # 加载标签
    label_data = pd.read_excel(label_path)

    # 数据合并
    new_data = pd.merge(label_data, new_data, on='ID', how='left')

    # 剔除缺失值
    new_data = new_data.dropna()

    # 保存新数据
    new_data.to_excel(output_path, index=False)
    return new_data

# 2022年数据
process_data('/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/5_Inp2022.xlsx',
               '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/0_Label22.xlsx',
              '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/6_FD2022.xlsx',
               'S3')

# 2023年数据
process_data('/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/5_Inp2023.xlsx',
             '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/0_Label23.xlsx',
             '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/6_FD2023.xlsx',
             'S4')