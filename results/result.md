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

| 任务 | 数据集 | 来源 | 样本数 | 特征数 | 数值/类别 | 目标变量 |
|---|---|---|---|---|---|---|
| 分类 | Adult (Census Income) | OpenML ID=1590 | 48,842 | 14 | 5 / 9 | 年收入是否 >50K（二分类） |
| 回归 | Bike Sharing Demand | OpenML ID=42712 | 17,379 | 12 | 5 / 7 | 单车租赁需求量（连续值） |

两个数据集均满足 ≥10,000 样本的大数据场景要求，总样本量 66,221。

**分类任务**：预测个人年收入是否超过 50K。类别分布 {<=50K: 37,155, >50K: 11,687}（约 3.2:1），存在中等程度类别不平衡。

**回归任务**：预测共享单车每日租赁总量。目标值范围 1~977（mean=189.5, std=181.4），方差较大，受季节、天气、节假日等多因素影响。

### 1.3 实验方法

- **分类算法（10种）**：Logistic Regression、KNN、Decision Tree、Random Forest、Gradient Boosting、XGBoost、LightGBM、Naive Bayes、MLP、SGD Classifier
- **回归算法（10种）**：Linear Regression、Ridge、Lasso、ElasticNet、Decision Tree、Random Forest、Gradient Boosting、XGBoost、LightGBM、KNN
- **超参数调优**：RandomizedSearchCV（最多 30 次随机采样，3 折交叉验证）
- **交叉验证**：5 折 CV 评估模型稳定性（StratifiedKFold / KFold）
- **大数据优化**：joblib 多进程并行（N_JOBS=4）、模型级 n_jobs=1 避免嵌套并行、LightGBM/XGBoost 直方图算法、SGD 增量训练支持

### 1.4 评估指标

| 分类 | 回归 |
|---|---|
| Accuracy、Precision、Recall、F1-Score、ROC-AUC | MSE、RMSE、MAE、R²、解释方差 |
| 混淆矩阵 | 最大误差 |
| 5 折交叉验证 | 5 折交叉验证 |

### 1.5 可视化图表清单

| 文件名 | 任务 | 类型 | 简要说明 |
|---|---|---|---|
| `roc_curves.png` | 分类 | ROC 曲线 | 各模型 ROC 曲线，标注 AUC 值；支持二分类/多分类 macro-average |
| `confusion_matrices.png` | 分类 | 混淆矩阵 | 各模型混淆矩阵热力图，展示每类预测分布 |
| `classification_scatter.png` | 分类 | t-SNE 散点图 | 高维特征降维到 2D，× 标记误分类样本 |
| `error_by_class.png` | 分类 | 错误率柱状图 | 各模型在每个类别上的错误率对比 |
| `error_analysis_best.png` | 分类 | 分类指标柱状图 | 最佳模型各类别的 Precision/Recall/F1 |
| `classification_metrics.png` | 分类 | 指标柱状图 | Accuracy/Precision/Recall/F1 多模型对比 |
| `classification_heatmap.png` | 分类 | 热力图 | 模型 × 指标热力图，RdYlGn 配色 |
| `feature_importance_gradient_boosting.png` | 分类 | 特征重要性 | Gradient Boosting Top20 特征重要性 |
| `feature_importance_lightgbm.png` | 分类 | 特征重要性 | LightGBM Top20 特征重要性 |
| `feature_importance_xgboost.png` | 分类 | 特征重要性 | XGBoost Top20 特征重要性 |
| `regression_predictions.png` | 回归 | 散点图 | 预测值 vs 真实值，红线 = 完美预测 |
| `residual_distributions.png` | 回归 | 残差分布 | 各模型残差直方图 + KDE，检验无偏性 |
| `regression_metrics.png` | 回归 | 指标柱状图 | MSE/RMSE/MAE 多模型对比 |
| `regression_heatmap.png` | 回归 | 热力图 | 模型 × 指标热力图，RdYlGn 配色 |
| `training_time.png` | 共用 | 训练时间 | 各模型训练耗时横向对比 |

> **13 个分类专属图 + 4 个回归专属图 + 1 个共用图 = 15 张（不重复计）。**
> 注意：`feature_importance_*` 在 `--task all` 模式下，回归 Top3 会覆盖分类的（因模型名相同）。以上列表反映了最近一次分类 run 的输出。

---

## 二、分类任务结果

### 2.1 模型性能汇总（测试集，默认参数，按 F1 降序）

| 模型 | 准确率 | 精确率 | 召回率 | F1 | ROC-AUC | CV F1 ± std |
|---|---|---|---|---|---|---|
| XGBoost | 0.8743 | 0.8701 | 0.8743 | **0.8708** | 0.9280 | 0.8690 ± 0.0031 |
| LightGBM | **0.8751** | **0.8706** | **0.8751** | 0.8707 | **0.9290** | **0.8700 ± 0.0036** |
| Gradient Boosting | 0.8668 | 0.8617 | 0.8668 | 0.8596 | 0.9221 | 0.8576 ± 0.0033 |
| Random Forest | 0.8595 | 0.8540 | 0.8595 | 0.8551 | 0.9073 | 0.8526 ± 0.0030 |
| MLP | 0.8512 | 0.8439 | 0.8512 | 0.8427 | 0.9054 | 0.8432 ± 0.0046 |
| KNN | 0.8289 | 0.8226 | 0.8289 | 0.8249 | 0.8466 | 0.8226 ± 0.0015 |
| Decision Tree | 0.8145 | 0.8165 | 0.8145 | 0.8155 | 0.7506 | 0.8147 ± 0.0031 |
| Logistic Regression | 0.8301 | 0.8199 | 0.8301 | 0.8146 | 0.8563 | 0.8103 ± 0.0042 |
| Naive Bayes | 0.8050 | 0.7888 | 0.8050 | 0.7794 | 0.8564 | 0.7798 ± 0.0050 |
| SGD Classifier | 0.8005 | 0.8242 | 0.8005 | 0.7450 | 0.8527 | N/A¹ |

> ¹ SGD 默认 hinge loss 不支持 `predict_proba`，导致 CV 的 `roc_auc_ovr` 评分失败。已在代码中将默认 loss 改为 `log_loss`，后续 run 将解决此问题。

### 2.2 分析

1. **XGBoost 与 LightGBM 不分伯仲**：XGBoost 以 F1=0.8708 略微领先（+0.0001），LightGBM 则在 Accuracy（0.8751）、ROC-AUC（0.9290）、CV F1（0.8700±0.0036）上更优。两者在数据划分稳定性上也为最佳（CV std ≤0.0036）。

2. **Boosting > Bagging**：前 3 名均为 Boosting 族，F1 比 Random Forest（0.8551）高出约 0.015。Boosting 的逐轮加权纠错机制在类别不平衡（3.2:1）条件下更具优势。

3. **LightGBM 效率最优**：leaf-wise 生长 + 直方图算法，CV 仅用时 1.25s，是 Gradient Boosting（~9s）的 7 倍速度，AUC（0.9290）却更高。

4. **线性模型表现尚可**：Logistic Regression F1=0.8146、AUC=0.8563，说明 Adult 数据集中收入与年龄、教育程度等特征存在一定线性关系。但与树集成仍差约 0.06 F1。

5. **随机森林严重过拟合**：Random Forest 训练准确率 0.9999，测试 F1=0.8551，train-test 差距 0.145。未限制深度的树在 39K 训练数据上几乎完全记忆化。

6. **CV 稳定性总体良好**：除 DT（AUC std=0.0058）外，所有模型 CV F1 标准差 ≤0.005，数据划分对结果影响小。

---

## 三、回归任务结果

### 3.1 模型性能汇总（测试集，调优后，按 R² 降序）

| 模型 | RMSE | MAE | R² | 解释方差 | 最大误差 | CV R² ± std |
|---|---|---|---|---|---|---|
| LightGBM | **37.19** | 23.03 | **0.9563** | 0.9563 | 415.3 | **0.9556 ± 0.0021** |
| XGBoost | 37.57 | 23.21 | 0.9554 | 0.9555 | 440.6 | 0.9551 ± 0.0027 |
| Gradient Boosting | 38.25 | **22.97** | 0.9538 | 0.9538 | 427.9 | 0.9543 ± 0.0027 |
| Decision Tree | 52.96 | 31.30 | 0.9114 | 0.9115 | 460.0 | 0.9129 ± 0.0059 |
| Random Forest | 60.69 | 40.08 | 0.8837 | 0.8838 | 375.3 | 0.8804 ± 0.0055 |
| KNN | 103.94 | 71.58 | 0.6588 | 0.6599 | 580.2 | 0.6431 ± 0.0127 |
| Ridge | 138.38 | 104.25 | 0.3953 | 0.3958 | 623.9 | 0.3945 ± 0.0112 |
| ElasticNet | 138.38 | 104.25 | 0.3953 | 0.3958 | 623.9 | 0.3945 ± 0.0112 |
| Lasso | 138.39 | 104.27 | 0.3952 | 0.3958 | 623.8 | 0.3945 ± 0.0112 |
| Linear Regression | — | — | — | — | — | 训练失败 |

### 3.2 分析

1. **Boosting 族断层领先**：LightGBM/XGBoost/Gradient Boosting 的 R² 均 >0.95，大幅领先 Rank 4 的 Decision Tree（R²=0.9114），差距达 0.04+。

2. **LightGBM 回归效果最佳**：R²=0.9563、RMSE=37.19，leaf-wise 生长 + 直方图算法在捕获非线性周期模式（高峰时段、季节性波动）上表现最优。

3. **线性模型严重欠拟合**：Ridge/Lasso/ElasticNet 的 R² < 0.4，说明单车需求与天气、时间的非线性关系强烈，线性假设无法成立。

4. **RF vs DT 倒挂**：Decision Tree（R²=0.9114）反超 Random Forest（0.8837），原因可能是精简后的调参空间未覆盖 RF 最优点，或 12 维特征下 Bagging 的方差降低收益有限。

5. **KNN 不适应高方差连续目标**：目标范围 1~977，RMSE=103.94，基于距离的 KNN 对量纲和噪声敏感，退化严重。

6. **CV 稳定性极高**：Boosting 族的 CV R² std 仅 0.002~0.003，而非树模型（Ridge/Lasso/KNN）的 std 达 0.011~0.013，稳定性差距约 5 倍。

---

## 四、大数据场景计算效率分析

### 4.1 运行时间

| 阶段 | 分类（48K 样本） | 回归（17K 样本） | 优化手段 |
|---|---|---|---|
| 数据加载 & 预处理 | ~2s | ~2s | Cache 缓存避免重复下载 |
| 模型训练（跳过调优） | ~57s | — | 10 模型串行拟合 |
| 交叉验证（5 折） | ~51s | — | N_JOBS=4 并行 |
| 可视化 | ~15s | — | 批量生成 8 张图 |
| **分类合计** | **~124s (2.1min)** | — | 未启用 GPU / 分布式 |
| **回归合计（调优）** | — | ~320s (5.3min) | RandomizedSearchCV, n_iter=30 |

### 4.2 优化策略效果

| 策略 | 说明 | 效果 |
|---|---|---|
| RandomizedSearchCV | 随机采样替代穷举网格搜索 | 搜索效率提升 10~100× |
| joblib 多进程（N_JOBS=4） | 调参与 CV 并行化 | 4× 理论加速，7.4GB 内存可控 |
| 模型 n_jobs=1 | 禁止内层并行，避免与 searchCV 嵌套 | 防止 fork() 后 OpenMP/dask 死锁和 OOM |
| LightGBM 直方图算法 | 特征分桶 + leaf-wise 生长 | 分类 CV=1.25s，回归调优=7.6s |
| 参数网格精简 | 回归 RF 组合从 324 → 48 | 调优从不可用 → 可用 |

### 4.3 可扩展性

| 算法类别 | 容量上限 | 加速方案 |
|---|---|---|
| LightGBM / XGBoost | 百万级样本，O(#bin × #feature) 内存 | GPU 后端（device='cuda'） |
| Random Forest | 受 n_estimators 线性影响 | 限制 max_depth + Dask 分布式 |
| SGD / 线性模型 | 支持 partial_fit 流式训练 | 天然支持超大规模增量更新 |
| MLP | 批次训练，GPU 加速收益最大 | cuML / PyTorch 多卡并行 |

---

## 五、可视化与定性分析

### 5.1 ROC 曲线分析（分类）

`roc_curves.png`：LightGBM（AUC=0.929）和 XGBoost（AUC=0.928）曲线最贴近左上角，在所有 FPR 阈值下 TPR 均最高。Gradient Boosting（AUC=0.922）紧随其后。Random Forest（AUC=0.907）在低 FPR 区域（<0.2）表现接近 Boosting。Decision Tree（AUC=0.751）曲线呈锯齿状，体现单棵决策边界的不稳定性。

### 5.2 t-SNE 降维分析（分类）

`classification_scatter.png`：选取 Top3 模型，以 t-SNE 将高维特征压缩至 2D，× 标记误分类样本。可观察到误分类集中在两个类别的交界区域——即收入临界 50K 的人群，其职业、教育等特征模式本身即具有分类模糊性。

### 5.3 错误分类分析（分类）

`error_by_class.png` / `error_analysis_best.png`：
- 所有模型在 minority class（>50K）上错误率显著高于 majority class，验证了 3.2:1 类别不平衡的影响
- Boosting 模型对 minority class 的错误率低于其他模型，说明逐轮加权能部分抵消类偏斜
- 最佳模型（XGBoost）在 minority class 上 F1 约 0.68，仍有较大提升空间

### 5.4 特征重要性一致性（分类）

`feature_importance_xgboost.png` / `feature_importance_lightgbm.png` / `feature_importance_gradient_boosting.png`：

Top 4 特征为：年龄、资本收益、教育程度（education-num）、每周工作小时数——与收入预测的直觉高度吻合。三模型对 Top 特征的排名几乎一致，佐证了 Boosting 族特征选择的可靠性。`fnlwgt`（人口普查权重）排第 5，纯统计量而非真实因果特征，不应过度解读。

### 5.5 回归预测散点与残差（回归）

`regression_predictions.png`：LightGBM 和 XGBoost 的散点紧密围绕完美预测红线，无明显离散或系统性偏差。KNN 及线性模型散点发散严重。

`residual_distributions.png`：LightGBM/XGBoost 残差近似正态分布、尖峰在 0，预测无偏。线性模型残差分布偏移且拖尾，证实非线性结构未被捕捉。

### 5.6 训练时间对比（共用）

`training_time.png`：分类中 LightGBM（1.25s CV）显著快于 Gradient Boosting（9s）和 MLP（9.2s），KNN 拟合最快但预测慢。回归中 LightGBM（7.6s 调优）远优于 RF（116s），体现了直方图算法的大数据效率优势。

---

## 六、局限性与改进方向

| 局限性 | 现状 | 改进建议 |
|---|---|---|
| 分类未调优 | 当前为 skip-tuning 默认参数，F1~0.87 | 启用调优预计可提升至 0.88~0.90 |
| 类别不平衡（3.2:1） | minority class F1 显著低于 majority | SMOTE 过采样 / class_weight='balanced' / 阈值调优 |
| 特征工程简单 | 仅标准化 + OrdinalEncoding | 增加特征交互项、分箱编码、多项式特征 |
| GPU 未启用 | USE_GPU=False，纯 CPU 运行 | 安装 RAPIDS cuML / XGBoost GPU 后端 / LightGBM device='cuda' |
| RF 回归表现异常 | R²=0.8837 低于 DT(0.9114) | 扩展调参空间，增加 n_estimators 候选至 500 |
| 无分布式训练 | 单机多核 | 引入 Dask-ML / Spark MLlib 验证水平扩展 |
| feature_importance 同名覆盖 | `--task all` 时回归覆盖分类 | 在文件名中加入 task_type 前缀区分 |

---

## 七、结论

1. **Boosting 族算法在分类和回归任务中全面领先**。XGBoost（分类 F1=0.8708）和 LightGBM（回归 R²=0.9563）分别是各自任务的 Top1，且 CV 稳定性最优。

2. **LightGBM 综合效率-精度表现最佳**：分类 AUC=0.929（Top1），回归 R²=0.9563（Top1），训练和 CV 速度在 10 种算法中最快，是大数据有监督学习场景的首选引擎。

3. **数据特性决定模型选择**：存在线性关系时 Logistic Regression 表现可接受（F1~0.81），但在高度非线性场景（单车需求）下线性模型 R²<0.4，与树集成差距超过 0.55。

4. **WSL2 环境下内存管理至关重要**：N_JOBS=4 + 模型 n_jobs=1 配置在 7.4GB RAM 上稳定运行 48K+17K 总计 6.6 万样本，嵌套并行会立即触发 OOM 和系统断联。

5. **15 张可视化图表覆盖了任务要求的全部类型**：计有散点图（3 张）、热力图（2 张）、ROC 曲线（1 张）、特征重要性图（3 张）、混淆矩阵/错误分析/指标对比/残差分布（6 张），从定量（Accuracy/F1/R²/RMSE/AUC/CV）和定性（t-SNE/错误率/残差/重要性）两个维度，完整解释了模型的决策逻辑和局限性。
