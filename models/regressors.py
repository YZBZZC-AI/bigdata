"""回归算法模块

实现 10 种有监督回归算法:
1. Linear Regression        — 线性基线
2. Ridge Regression         — L2 正则化
3. Lasso Regression         — L1 正则化（含特征选择）
4. ElasticNet               — L1+L2 正则化
5. Decision Tree Regressor  — 树基线
6. Random Forest Regressor  — Bagging 集成
7. Gradient Boosting Regr.  — Boosting 集成
8. XGBoost Regressor        — 优化的梯度提升
9. LightGBM Regressor       — 直方图梯度提升（大数据友好）
10. KNN Regressor            — 基于实例

所有模型均支持 n_jobs 并行以优化大数据场景下的计算效率。
"""

from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
)
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from config import RANDOM_STATE, N_JOBS


def get_regressors() -> dict:
    """返回所有回归器字典 {name: (model, param_grid)}"""
    models = {
        # ── 线性模型 ──
        'linear_regression': (
            LinearRegression(n_jobs=N_JOBS),
            {}  # 无需要调优的超参
        ),

        # ── L2 正则化 ──
        'ridge': (
            Ridge(random_state=RANDOM_STATE),
            {
                'alpha': [0.01, 0.1, 1, 10, 100, 1000],
                'solver': ['auto', 'cholesky', 'sag'],
            }
        ),

        # ── L1 正则化 ──
        'lasso': (
            Lasso(random_state=RANDOM_STATE, max_iter=2000),
            {
                'alpha': [1e-4, 1e-3, 1e-2, 0.1, 1, 10],
                'selection': ['cyclic', 'random'],
            }
        ),

        # ── L1+L2 正则化 ──
        'elasticnet': (
            ElasticNet(random_state=RANDOM_STATE, max_iter=2000),
            {
                'alpha': [1e-4, 1e-3, 1e-2, 0.1, 1, 10],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                'selection': ['cyclic', 'random'],
            }
        ),

        # ── 树基线 ──
        'decision_tree': (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 5, 10],
            }
        ),

        # ── Bagging 集成 ──
        # n_jobs=1 避免与 RandomizedSearchCV 的 joblib 并行产生嵌套死锁/内存耗尽
        'random_forest': (
            RandomForestRegressor(
                random_state=RANDOM_STATE, n_jobs=1,
            ),
            {
                # 精简搜索空间：去掉 n_estimators=500 和 max_depth=None 避免
                # 在 WSL2 上单次 fit 耗时过长（>60s），导致 RandomizedSearchCV
                # 整体时间爆炸
                'n_estimators': [100, 200],
                'max_depth': [10, 20, 30],
                'min_samples_split': [5, 10],
                'min_samples_leaf': [2, 4],
                'max_features': ['sqrt', 'log2'],
            }
        ),

        # ── Boosting 集成 (sklearn) ──
        'gradient_boosting': (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7, 10],
                'min_samples_split': [2, 5, 10],
                'subsample': [0.7, 0.8, 1.0],
            }
        ),

        # ── XGBoost ──
        # n_jobs=1 避免与 RandomizedSearchCV 的 joblib 并行产生嵌套死锁/内存耗尽
        'xgboost': (
            XGBRegressor(
                random_state=RANDOM_STATE, n_jobs=1,
                verbosity=0,
            ),
            {
                'n_estimators': [100, 200, 500],
                'learning_rate': [0.01, 0.05, 0.1, 0.3],
                'max_depth': [3, 5, 7, 10],
                'subsample': [0.7, 0.8, 1.0],
                'colsample_bytree': [0.7, 0.8, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 0.1, 0],
            }
        ),

        # ── LightGBM（大数据场景下效率最高的算法之一）──
        # 注意: n_jobs=1 避免与 RandomizedSearchCV 的并行产生嵌套死锁
        'lightgbm': (
            LGBMRegressor(
                random_state=RANDOM_STATE, n_jobs=1,
                verbose=-1,
            ),
            {
                'n_estimators': [100, 200, 500],
                'learning_rate': [0.01, 0.05, 0.1, 0.3],
                'max_depth': [3, 5, 7, 10, -1],
                'num_leaves': [15, 31, 63, 127],
                'subsample': [0.7, 0.8, 1.0],
                'colsample_bytree': [0.7, 0.8, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [0, 0.1, 1],
            }
        ),

        # ── 基于实例 ──
        'knn': (
            KNeighborsRegressor(n_jobs=N_JOBS),
            {
                'n_neighbors': [3, 5, 7, 11, 15, 21],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan'],
            }
        ),
    }

    return models
