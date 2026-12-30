# 电商会话购买意向预测

基于 UCI **Online Shoppers Purchasing Intention Dataset** 的电商会话购买意向二分类项目。项目包含数据审计、目标变量分析、探索性数据分析、逻辑回归与随机森林建模、交叉验证调参、测试集评估、阈值分析、特征解释和误差分析。

本仓库包含**源代码、说明文件和原始/去重数据**。运行结果和最终报告不随仓库提交；运行脚本后会自动生成全部指标表和图表。

## 1. 仓库内容

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   │   ├── online+shoppers+purchasing+intention+dataset.zip
│   │   └── online_shoppers_intention.csv
│   └── processed/
│       └── online_shoppers_intention_dedup.csv
└── src/
    ├── audit_target_analysis.py
    ├── eda_supplement.py
    └── modeling.py
```

| 文件 | 作用 |
|---|---|
| `src/audit_target_analysis.py` | 数据审计、目标变量分析、U 检验、卡方检验、探索性图表 |
| `src/eda_supplement.py` | 数值特征分布图和类别频数图 |
| `src/modeling.py` | 分层划分、预处理、调参、随机森林简单模型选择、测试集评估、阈值分析与特征解释 |

## 2. 数据

### 2.1 数据来源

- 数据集：Online Shoppers Purchasing Intention Dataset
- 来源：UCI Machine Learning Repository，数据集 ID **468**
- DOI：`10.24432/C5F88Q`
- 数据页面：<https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset>
- 官方下载地址：<https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip>
- 许可：CC BY 4.0

数据为会话级记录，不是用户表或订单表。每行包含 17 个输入特征和一个布尔目标 `Revenue`：1 表示该会话以购买结束，0 表示未购买。

### 2.2 仓库内数据文件

| 文件 | 内容 |
|---|---|
| `data/raw/online+shoppers+purchasing+intention+dataset.zip` | UCI 官方压缩包 |
| `data/raw/online_shoppers_intention.csv` | 原始 CSV，12,330 行 × 18 列 |
| `data/processed/online_shoppers_intention_dedup.csv` | 删除 125 条完全重复行后的分析数据，12,205 行 |

三个脚本可直接使用仓库内的两个 CSV 文件，无需先联网下载。

### 2.3 数据质量要点

- 原始数据无缺失值、无负数、无取值越界；
- 原始数据中存在 **125 条额外的完全重复行**，涉及 76 个重复组、201 条记录，额外重复行全部为未购买会话；
- 删除完全重复行后得到 12,205 条记录，其中购买会话 1,908 条，正类率为 15.63%；
- 原始样本的多数类基线 Accuracy 约为 84.37%，但 Recall 和 F1 均为 0；
- 数值特征存在零膨胀和右偏，分析中不机械删除零值或 IQR 异常值。

## 3. 运行环境

- Python **3.14.3**
- pandas **3.1.1**
- NumPy **2.4.4**
- SciPy **1.17.1**
- scikit-learn **1.8.0**
- Matplotlib **3.11.2**

完整依赖见 [`requirements.txt`](requirements.txt)。该文件固定了本项目实际使用的版本；不同 Python 或包版本可能导致轻微数值差异。

## 4. 复现步骤

在项目根目录执行：

```bash
# 1. 创建并激活虚拟环境（Windows 示例）
python -m venv .venv
.venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行分析（数据文件已随仓库提供）
python src/audit_target_analysis.py
python src/eda_supplement.py
python src/modeling.py
```

三个脚本依次生成：

```text
outputs/
├── analysis_metadata.json
├── modeling_metadata.json
├── tables/
└── figures/
```

所有随机过程均设置 `random_state=42`；复现过程无需网络。

三个脚本均根据自身所在路径定位项目根目录，因此可以在任意工作目录运行；为便于命令执行，以上示例均在项目根目录操作。

> 去重规则：`data/processed/online_shoppers_intention_dedup.csv` 由原始 CSV 执行 `drop_duplicates()` 得到，只删除 18 列完全相同的额外重复行，不做缺失值填补、缩尾或特征修改。

## 5. 方法概述

- **数据审计与 EDA**：检查缺失、重复、取值范围和类别分布；数值特征使用 Mann–Whitney U 检验并报告 rank-biserial 和 Spearman 相关；类别特征使用 Pearson 卡方、Cramér's V，检验时将频数小于 50 的水平合并为 `Other_rare`；17 项检验做 BH-FDR 校正。
- **预处理**：所有步骤均在 `Pipeline` 内拟合。数值特征做中位数插补和标准化；4 个右偏特征 `Administrative_Duration`、`Informational_Duration`、`ProductRelated_Duration`、`PageValues` 额外做 `log1p`；类别特征做独热编码，逻辑回归使用 `drop="first"`，随机森林保留全部水平。
- **模型与调参**：去重数据按 `Revenue` 分层划分 80/20。训练集采用分层 5 折交叉验证和 PR-AUC 调参；逻辑回归调 `C`、`class_weight`；随机森林固定 `n_estimators=300`、`class_weight="balanced"`，调 `max_depth`、`min_samples_leaf`。
- **简单模型优先**：全网格 CV 最优的随机森林（`max_depth=None, min_samples_leaf=1`）训练内部 PR-AUC 为 1.000；按“CV 均值不低于最佳均值减 1 倍折间标准差，优先选更简单模型”的规则，最终采用 `max_depth=16, min_samples_leaf=5`。
- **阈值**：在训练集 OOF 预测上按 F1 最大选择阈值，测试集只用于固定阈值后的最终评估。

## 6. 主要结果

默认阈值 0.5 下的测试集结果：

| 模型 | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| 逻辑回归（原始） | 0.8505 | 0.6249 | 0.9109 | 0.6634 |
| 逻辑回归（log1p） | **0.9005** | 0.6543 | 0.9234 | 0.7042 |
| 随机森林（简单模型优先） | 0.8783 | **0.6667** | **0.9282** | **0.7213** |

- 最终随机森林的排序指标（ROC-AUC、PR-AUC）最高；逻辑回归 log1p 的 Accuracy 最高，逻辑回归原始版的默认阈值 Recall 最高（0.7958）。
- OOF 阈值调整后，逻辑回归 log1p 与最终随机森林的 F1 分别为 0.6747 和 0.6727，二者非常接近。
- 模型高度依赖 `PageValues`；最终随机森林训练内部 PR-AUC 为 0.911、CV 为 0.726，过拟合差距仍存在。

## 7. 输出说明

运行脚本后会在本地生成结果目录（不随仓库提交）：

| 路径 | 内容 |
|---|---|
| `outputs/tables/model_comparison.csv` | 最终模型与多数类基线的测试集指标 |
| `outputs/tables/model_cv_results.csv` | 全部调参候选的 CV 与训练内部分数 |
| `outputs/tables/rf_simplification_selection.csv` | 随机森林简单模型优先规则与选中参数 |
| `outputs/tables/threshold_best.csv` | 训练集 OOF 最佳阈值 |
| `outputs/tables/threshold_adjusted_test_metrics.csv` | 固定 OOF 阈值后的测试集指标 |
| `outputs/tables/lr_coefficients.csv` | 逻辑回归系数与优势比 |
| `outputs/tables/rf_permutation_importance.csv` | 随机森林置换重要性 |
| `outputs/figures/` | 探索性分析图和模型结果图 |
| `outputs/modeling_metadata.json` | 数据哈希、随机种子、网格和简单模型规则等元数据 |

## 8. 局限性

1. 数据只覆盖约一年且没有精确日期，不能做严格的时间外推；
2. 没有独立外部数据验证；
3. 没有用户 ID、商品、订单金额或营销活动详情；
4. `PageValues` 来自 Google Analytics，预测时点是否可得需要核实，且未做移除 `PageValues` 的消融实验；
5. 未做概率校准；随机森林的预测概率尺度可能受类别权重影响；
6. 随机森林使用简单模型优先规则后仍有约 0.185 的训练—CV PR-AUC 差距，过拟合风险未被完全消除；
7. 未系统加入 `TotalPages`、`TotalDuration` 等衍生特征。

## 9. 引用

Sakar C, Kastro Y. Online Shoppers Purchasing Intention Dataset [Dataset]. UCI Machine Learning Repository, 2018. DOI: 10.24432/C5F88Q.

```bibtex
@misc{sakar2018online,
  author       = {Sakar, C. and Kastro, Y.},
  title        = {Online Shoppers Purchasing Intention Dataset},
  year         = {2018},
  publisher    = {UCI Machine Learning Repository},
  doi          = {10.24432/C5F88Q},
  url          = {https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset}
}
```
