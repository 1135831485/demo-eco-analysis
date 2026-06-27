# 电商销售数据分析与预测

一个完整的数据分析项目，展示数据清洗、EDA、可视化、机器学习预测全流程。

## 🛠️ 技术栈

| 技术 | 用途 |
|------|------|
| pandas | 数据处理与分析 |
| numpy | 数值计算 |
| matplotlib / plotly | 可视化 |
| scikit-learn | 机器学习建模 |
| Jupyter Notebook | 交互式分析 |

## 📁 项目结构

```
demo-eco-analysis/
├── data/
│   └── sales_data.csv        # 原始数据（含脏数据）
├── output/
│   ├── dashboard.html        # 交互式仪表盘
│   ├── category_analysis.png # 品类分析图
│   ├── correlation_heatmap.png
│   └── report.txt            # 分析报告
├── main.py                   # 主程序
├── generate_data.py          # 数据生成器
├── requirements.txt          # 依赖
└── README.md
```

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 生成示例数据并运行分析
python main.py

# 3. 查看结果
open output/dashboard.html
```

## 📊 功能特性

### 数据清洗
- 缺失值处理（删除/填充）
- 异常值检测（IQR方法）
- 数据类型转换
- 特征工程

### 探索性分析
- 核心指标概览（营收、客单价、评分）
- 品类排名分析
- 时间维度聚合

### 可视化
- 交互式仪表盘（Plotly）
- 品类营收对比图
- 特征相关性热力图

### 机器学习
- 随机森林预测模型
- 特征重要性分析
- 模型评估（MAE, RMSE, R2）

## 📈 示例输出

| 指标 | 数值 |
|------|------|
| 总营收 | ¥2,458,320 |
| 订单数 | 4,850 |
| 平均客单价 | ¥506.87 |
| 模型 R² | 0.89 |

## 🎯 接单说明

本项目可用于：
- 📊 电商/零售数据分析接单
- 🤖 预测建模项目展示
- 📈 数据可视化服务

---

*作者: [@yourname](https://github.com/yourname)*
