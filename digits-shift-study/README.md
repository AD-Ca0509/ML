# 图像平移对手写数字识别的影响

本科机器学习课程项目。用 scikit-learn 自带的 Digits 数据集比较逻辑回归、5 近邻和 RBF 核 SVM，再用同参数的 SVM 评估 1 像素平移增强。三种测试条件是原图、四个方向各平移 1 像素、四个方向各平移 2 像素。

## 复现

实测环境为 Python 3.14.0。建议在这个版本的 Python 虚拟环境中运行。安装依赖后，数据随 scikit-learn 一起提供，实验可离线运行。

```text
python -m pip install -r requirements.txt
python run_experiment.py
```

默认生成到 `results/`，可用 `python run_experiment.py --out reproduced` 写到单独目录。脚本运行时在控制台打印测试准确率和宏平均 F1。无需 GPU。

## 实验设计

1. 抽查数据形状、像素范围、缺失和完全重复图像。将 8×8 图像展开成 64 维，像素除以 16。
2. 用固定随机种子 42 按标签分层，将 1,797 张图分成 1,347 张训练图和 450 张测试图。
3. 在训练集上做 5 折分层交叉验证。每次拟合增强版 SVM 时，只把本折用于拟合的图像及其四个 1 像素平移版本放入训练数据。固定分类器参数。
4. 用完整训练集重新训练。四组模型预测相同的留出测试图片及其平移版本。准确率和宏平均 F1 在对应强度的四个方向合并后计算。
5. 用配对 Bootstrap 估计两种 SVM 的准确率差。每次抽取原始测试图片编号，同时保留该编号对应的所有方向和两组模型预测。

## 留出集结果

| 模型 | 原图准确率 | 平移 1 像素 | 平移 2 像素 |
| --- | ---: | ---: | ---: |
| 逻辑回归 | 96.22% | 40.83% | 9.17% |
| 5 近邻 | 98.44% | 60.67% | 13.39% |
| SVM | 99.11% | 53.89% | 11.06% |
| SVM 加平移增强 | 99.33% | 98.94% | 41.50% |

每个平移强度有 450 张原图派生的 1,800 条预测。增强只覆盖 1 像素平移，2 像素结果反映本实验中对更大位移的表现。模拟同时改变笔画位置并可能裁切边缘。数据划分按图片进行，跨书写者性能需要额外验证。

运行脚本后可在输出目录查看准确率曲线、混淆矩阵以及逐图预测。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `data_audit.json`、`class_counts.csv` | 样本数、像素统计、划分及运行版本 |
| `cross_validation.csv` | 训练集内每折的准确率、宏平均 F1 |
| `test_metrics.csv` | 留出测试结果，按模型和强度汇总 |
| `test_predictions.csv` | 每张测试图在不同条件下的真实和预测标签，`image_id` 是数据集零基行号 |
| `paired_bootstrap.csv` | 增强版减普通 SVM 的准确率差及 95% 区间，以比例为单位 |
| `directions.csv` | 各方向上的表现及平均像素强度保留比例 |
| `confusion_1px.csv`、`class_recall_1px.csv` | 1 像素测试的两种 SVM 混淆矩阵和逐类召回率 |
| `accuracy.png`、`confusion_1px.png`、`translation_example.png` | 准确率曲线、混淆矩阵和平移示例 |

## 数据来源

Alpaydin, E., & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository. [数据集及引用](https://doi.org/10.24432/C50P49)。本项目通过 [`sklearn.datasets.load_digits`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) 读取 UCI 数据的 1,797 张测试子集，并在该子集中进行自己的训练集和测试集划分。
