"""全局配置文件"""

import os
import multiprocessing

# ── 路径 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')

for d in [RESULTS_DIR, FIGURES_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── 数据集设置 ──
CLASSIFICATION_DATASET_ID = 1590      # OpenML ID: adult (Census Income), ~49K samples
REGRESSION_DATASET_ID = 42712        # OpenML ID: Brazilian housing (or bike_sharing=42712)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ── 交叉验证 ──
CV_FOLDS = 5

# ── 超参数调优 ──
TUNING_METHOD = 'random'            # 'grid' | 'random'
N_ITER_RANDOM_SEARCH = 30
TUNING_CV = 3
TUNING_SCORING_CLF = 'f1'           # 分类调优指标
TUNING_SCORING_REG = 'neg_mean_squared_error'  # 回归调优指标

# ── 计算效率优化 ──
# WSL2 环境下内存有限（7.4GB），并行数不宜过高，避免 OOM 导致 VM 断联
# RandomizedSearchCV 使用 joblib loky 后端 fork 子进程，每个子进程会复制
# 父进程内存（包括数据集），并行数 × 单进程内存 ≈ 总内存占用
# N_JOBS=4 在 7.4GB RAM 上稳定，>16GB 可调高
N_JOBS = 4
USE_GPU = False                     # 设为 True 以启用 RAPIDS cuML（需安装）

# ── 可视化 ──
FIGURE_DPI = 150
FIGURE_FORMAT = 'png'

# ── 算法启用开关 ──
ENABLED_CLASSIFIERS = [
    'logistic_regression',
    'knn',
    'decision_tree',
    'random_forest',
    'gradient_boosting',
    'xgboost',
    'lightgbm',
    'naive_bayes',
    'mlp',
    'sgd_classifier',
]

ENABLED_REGRESSORS = [
    'linear_regression',
    'ridge',
    'lasso',
    'elasticnet',
    'decision_tree',
    'random_forest',
    'gradient_boosting',
    'xgboost',
    'lightgbm',
    'knn',
]
