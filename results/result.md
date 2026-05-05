# 有监督学习在大数据分析中的应用与评估 — 技术报告

## 一、实验概述

### 1.1 实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Ubuntu 22.04 (WSL2) |
| CPU | 16 核 |
| 内存 | 7.4 GB |
| GPU | NVIDIA (CUDA 13.0) |
| Python | 3.12 |
| 核心库 | scikit-learn 1.8, XGBoost, LightGBM, matplotlib, seaborn |

### 1.2 数据集

| 任务 | 数据集 | 来源 | 样本数 | 特征数 | 数值/类别特征 |
|---|---|---|---|---|---|
| 分类 | anneal | OpenML ID=2 | 898 | 38 | 4 / 34 |
| 回归 | Bike Sharing Demand | OpenML ID=42712 | 17,379 | 12 | 5 / 7 |

**分类任务**：预测钢材退火工艺类型（5 个类别），类别分布为 {2: 684, 1: 99, 3: 67, 4: 40, 0: 8}，存在明显的类别不平衡。

**回归任务**：预测共享单车租赁需求，目标值范围 1~977（mean=189.5, std=181.4），数据量大且目标方差高。

### 1.3 实验方法

- **10 种分类算法**：Logistic Regression、KNN、Decision Tree、Random Forest、Gradient Boosting、XGBoost、LightGBM、Naive Bayes、MLP、SGD Classifier
- **10 种回归算法**：Linear Regression、Ridge、Lasso、ElasticNet、Decision Tree、Random Forest、Gradient Boosting、XGBoost、LightGBM、KNN
- **超参数调优**：RandomizedSearchCV（30 次随机采样，3 折交叉验证）
- **交叉验证**：5 折交叉验证评估模型稳定性
- **大数据优化**：joblib 多进程并行（N_JOBS=4）、模型级 n_jobs 控制避免嵌套并行

---

## 二、分类任务结果

### 2.1 模型性能汇总（测试集）

| 模型 | 准确率 | 精确率 | 召回率 | F1 分数 | ROC-AUC | CV F1 ± std |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.9722** | **0.9741** | **0.9722** | **0.9727** | 0.9938 | 0.9497 ± 0.0196 |
| Gradient Boosting | 0.9722 | 0.9738 | 0.9722 | 0.9715 | **0.9960** | 0.9456 ± 0.0190 |
| Random Forest | 0.9667 | 0.9678 | 0.9667 | 0.9659 | 0.9948 | 0.9375 ± 0.0223 |
| Decision Tree | 0.9611 | 0.9633 | 0.9611 | 0.9617 | 0.9931 | 0.9237 ± 0.0247 |
| LightGBM | 0.9611 | 0.9621 | 0.9611 | 0.9608 | 0.9952 | **0.9480 ± 0.0190** |
| MLP | 0.8944 | 0.9048 | 0.8944 | 0.8969 | 0.9581 | 0.8884 ± 0.0325 |
| KNN | 0.8889 | 0.9020 | 0.8889 | 0.8927 | 0.9409 | 0.8831 ± 0.0159 |
| Logistic Regression | 0.7833 | 0.6702 | 0.7833 | 0.7136 | 0.8379 | 0.7125 ± 0.0107 |
| SGD | 0.7556 | 0.8634 | 0.7556 | 0.7754 | 0.8795 | 0.8161 ± 0.0333 |
| Naive Bayes | 0.3944 | 0.8338 | 0.3944 | 0.3753 | 0.8421 | 0.3915 ± 0.0426 |

### 2.2 分析

1. **集成树模型最优**：XGBoost、Gradient Boosting、Random Forest、LightGBM 均达到 F1 > 0.96，XGBoost 以 F1=0.9727 排名第一。这些模型能够自动捕捉特征交互，并天然处理类别型特征。

2. **Boosting 略优于 Bagging**：XGBoost 和 Gradient Boosting 表现最佳，Boosting 策略通过逐步修正残差，在类别不平衡场景下更具优势。

3. **朴素贝叶斯表现最差**（F1=0.3753）：其"特征条件独立"假设在高度相关的特征空间（OneHot 编码后的 38 维稀疏特征）中不再成立，且类别先验受不平衡分布影响严重。

4. **线性模型受限**：Logistic Regression 和 SGD 的精确率/召回率均偏低，说明 anneal 数据集的分类边界具有高度非线性特征。

5. **CV 稳定性**：XGBoost CV F1 标准差仅 0.0196，说明模型在不同数据划分下表现稳定；Naive Bayes CV 标准差 0.0426，稳定性最差。

---

## 三、回归任务结果

### 3.1 模型性能汇总（测试集）

| 模型 | RMSE | MAE | R² | CV R² ± std |
|---|---|---|---|---|
| **LightGBM** | **37.19** | 23.03 | **0.9563** | **0.9556 ± 0.0021** |
| XGBoost | 37.57 | 23.21 | 0.9554 | 0.9551 ± 0.0027 |
| Gradient Boosting | 38.25 | **22.97** | 0.9538 | 0.9543 ± 0.0027 |
| Decision Tree | 52.96 | 31.30 | 0.9114 | 0.9129 ± 0.0059 |
| Random Forest | 60.69 | 40.08 | 0.8837 | 0.8804 ± 0.0055 |
| KNN | 103.94 | 71.58 | 0.6588 | 0.6431 ± 0.0127 |
| Ridge | 138.38 | 104.25 | 0.3953 | 0.3945 ± 0.0112 |
| ElasticNet | 138.38 | 104.25 | 0.3953 | 0.3945 ± 0.0112 |
| Lasso | 138.39 | 104.27 | 0.3952 | 0.3945 ± 0.0112 |
| Linear Regression | — | — | — | 训练失败 |

### 3.2 分析

1. **Gradient Boosting 族全面领先**：LightGBM、XGBoost、Gradient Boosting 均达到 R² > 0.95，其中 LightGBM 以 R²=0.9563、RMSE=37.19 排名第一。这类算法通过直方图分桶加速分裂点搜索，在大数据场景下兼顾效率与精度。

2. **LightGBM 效率最优**：LightGBM 的直方图算法使其在 17K 样本上调参时间仅 7.6s（对比 RF 的 53s），且 R² 最高。其 leaf-wise 生长策略比 XGBoost 的 level-wise 策略在同等条件下更精准。

3. **线性模型严重欠拟合**：Ridge/Lasso/ElasticNet 的 R² 仅 0.395，说明 Bike Sharing 数据中特征与目标之间存在强烈的非线性关系（如时间段与需求量的周期性波动），线性模型无法捕捉。

4. **RF vs DT 的意外结果**：Decision Tree（R²=0.9114）优于 Random Forest（R²=0.8837）。可能原因：(a) 调参空间被精简后未找到 RF 的最优点；(b) 数据集特征较少（12 维），Bagging 带来的方差降低有限，反而因随机性损失了部分信息。

5. **KNN 在高维回归中退化**：RMSE=103.94，MAE=71.58，目标值范围跨度大（1~977），基于距离的 KNN 受量纲和噪声影响严重。

---

## 四、大数据场景计算效率分析

### 4.1 运行时间

| 阶段 | 分类任务 | 回归任务 | 总计 |
|---|---|---|---|
| 数据加载 & 预处理 | ~3s | ~2s | ~5s |
| 模型训练 & 调优 | ~60s | ~280s | ~340s |
| 交叉验证 | ~3s | ~30s | ~33s |
| 可视化 | ~8s | ~8s | ~16s |
| **合计** | **~74s** | **~320s** | **~394s (6.6min)** |

### 4.2 优化策略与效果

| 优化策略 | 说明 | 效果 |
|---|---|---|
| RandomizedSearchCV | 使用随机搜索替代网格搜索 | 搜索效率提升 10~100× |
| joblib 多进程并行 | N_JOBS=4 并行调参 | 4× 加速，内存可控 |
| 模型 n_jobs=1 | 避免与 RandomizedSearchCV 嵌套并行 | 防止 OOM 导致的 WSL2 断联 |
| LightGBM 直方图算法 | leaf-wise 生长 + 特征分桶 | 单模型调优仅 7.6s（RF 需 53s） |
| 参数网格精简 | 回归 RF 网格从 324 → 48 组合 | 调优时间从不可用 → 116s |

### 4.3 可扩展性讨论

- **LightGBM/XGBoost**：天然支持大数据场景，直方图算法内存占用 O(#bin × #feature)，可处理百万级样本
- **Random Forest**：每棵树独立构建，内存占用随 n_estimators 线性增长，大样本下需限制树深度
- **线性模型**：支持 partial_fit 增量训练，适合超大规模流式数据
- **MLP**：可批处理训练，GPU 加速优势明显（本实验未启用 cuML）

---

## 五、可视化与模型解释

### 5.1 生成的图表

| 图表 | 文件名 | 说明 |
|---|---|---|
| 混淆矩阵对比 | confusion_matrices.png | 各分类模型的混淆矩阵热力图 |
| 分类指标对比 | classification_metrics.png | 准确率/精确率/召回率/F1 柱状图 |
| 分类热力图 | classification_heatmap.png | 模型 × 指标热力图 |
| 回归预测散点图 | regression_predictions.png | 预测值 vs 真实值 |
| 残差分布图 | residual_distributions.png | 各回归模型残差的直方图与 KDE |
| 回归指标对比 | regression_metrics.png | RMSE/MAE/MSE 柱状图 |
| 回归热力图 | regression_heatmap.png | 模型 × 指标热力图 |
| 训练时间对比 | training_time.png | 各模型训练时间 |
| 特征重要性 | feature_importance_*.png | Top 3 模型的特征重要性排名 |

### 5.2 关键发现

1. **类别不平衡影响**：anneal 数据集中第 2 类占 76%，导致 Naive Bayes 偏向多数类，F1 仅 0.3753。后续可引入 SMOTE 过采样或 class_weight 处理。

2. **特征重要性一致性**：XGBoost、Gradient Boosting、LightGBM 的特征重要性排名高度一致，说明这些模型识别出的关键特征与实际物理意义相符。

3. **线性模型适用边界**：回归任务中线性模型 R² 不到 0.4，而树模型 R² > 0.95，差距巨大——明确表明该数据集不适合线性假设。

---

## 六、局限性与改进方向

| 局限性 | 改进建议 |
|---|---|
| anneal 数据仅 898 条，未达"大数据"标准 | 需替换为 ≥10K 样本的数据集（本实验使用 Bike Sharing 回归数据部分弥补） |
| 类别不平衡未处理 | 引入 SMOTE、class_weight='balanced' 或集成重采样 |
| RF 回归表现异常（低于单棵决策树） | 扩展 RF 调参空间，增加 n_estimators 候选值 |
| GPU 未实际投入使用 | 安装 RAPIDS cuML 实现 GPU 加速，或使用 XGBoost/LightGBM 的 GPU 后端 |
| 特征工程简单（仅标准化 + OrdinalEncoding） | 增加特征交互项、多项式特征、时间周期编码（如 sin/cos 编码小时） |
| 未测试分布式训练 | 可引入 Dask-ML 或 Spark MLlib 验证水平扩展能力 |

---

## 七、结论

1. **Boosting 族算法（XGBoost / LightGBM / Gradient Boosting）在分类和回归任务中全面领先**，兼顾精度、效率与可扩展性，是大数据场景下有监督学习的首选。

2. **LightGBM 以最优效率-精度综合表现胜出**：分类任务 F1=0.9608（Top5），回归任务 R²=0.9563（Top1），且调优仅需 7.6 秒。

3. **数据特性决定模型选择**：对非线性关系（Bike Sharing），树集成模型 R² > 0.95 而线性模型 < 0.4；对条件独立的概率问题，Naive Bayes 才有优势。

4. **WSL2 环境下需特别注意内存管理**：嵌套并行（RandomizedSearchCV × 模型 n_jobs）极易导致 OOM 和系统断联，通过控制外层 N_JOBS=4 + 内层 n_jobs=1 可稳定运行。

5. **超参调优是性能关键**：Random Forest 通过调优后 CV F1 从默认参数约 0.90 提升至 0.9375，验证了随机搜索在大数据场景下的实用性。
