import pandas as pd

pd.set_option('display.max_rows', 1000)
pd.set_option('display.max_columns', 1000)
pd.set_option('display.width', 1000)

def process_data(file_path):
    # 读取数据集
    data = pd.read_excel(file_path)

    # 提取前四列样本和标签
    sample = data.iloc[:, :4]

    # 第一个数据集: 纯光谱特征(HF)
    feature1 = pd.concat([
        data.iloc[:, 9:14],   # T1的特征 10-14列
        data.iloc[:, 19:24],  # T2的特征 20-24列
        data.iloc[:, 29:34]   # T3的特征 30-34列
    ], axis=1)
    print("纯光谱前3行:\n", feature1.head(3))
    print("纯光谱特征形状：", feature1.shape)

    # 第二个数据集: 光谱特征+营养参数(HF+BCP)
    feature2 = pd.concat([
        data.iloc[:, 4:6],    # 第5-6列 cNg cNt
        data.iloc[:, 9:14],   # T1的特征 10-14列
        data.iloc[:, 14:16],  # T1的特征 15-16列
        data.iloc[:, 19:24],  # T2的特征 20-24列
        data.iloc[:, 24:26],  # T2的特征 25-26列
        data.iloc[:, 29:34]   # T3的特征 30-34列
    ], axis=1)
    print("光谱特征+营养参数前3行:\n", feature2.head(3))
    print("光谱特征+营养参数形状：", feature2.shape)

    # 第三个数据集: 光谱特征+植被参数(HF+BPP)
    feature3 = pd.concat([
        data.iloc[:, 6:14],   # T1的特征 7-14列
        data.iloc[:, 16:24],  # T2的特征 17-24列
        data.iloc[:, 26:34]   # T3的特征 27-34列
    ], axis=1)
    print("光谱特征+植被参数前3行:\n", feature3.head(3))
    print("光谱特征+植被参数形状：", feature3.shape)

    # 合并样本和标签数据到每个新的数据集中
    dataset1 = pd.concat([sample, feature1], axis=1)
    dataset2 = pd.concat([sample, feature2], axis=1)
    dataset3 = pd.concat([sample, feature3], axis=1)

    return dataset1, dataset2, dataset3

def save_to_excel(datasets, year):
    # 输出每个数据集为一个独立的Excel文件
    output_file1 = f'/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/7_SP{year}.xlsx'
    output_file2 = f'/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/7_NP{year}.xlsx'
    output_file3 = f'/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/7_VP{year}.xlsx'

    # 保存每个数据集到不同的Excel文件
    datasets[0].to_excel(output_file1, index=False)
    datasets[1].to_excel(output_file2, index=False)
    datasets[2].to_excel(output_file3, index=False)

def main():
    # 处理2022年数据
    data_22 = '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/6_FD2022.xlsx'
    dataset1_22, dataset2_22, dataset3_22 = process_data(data_22)
    save_to_excel([dataset1_22, dataset2_22, dataset3_22], year=2022)

    # 处理2023年数据
    data_23 = '/Users/luoluo/Documents/PyWorks/Yi_Pre/Data/6_FD2023.xlsx'
    dataset1_23, dataset2_23, dataset3_23 = process_data(data_23)
    save_to_excel([dataset1_23, dataset2_23, dataset3_23], year=2023)

if __name__ == "__main__":
    main()
