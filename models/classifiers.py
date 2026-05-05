"""分类算法模块

实现 10 种有监督分类算法:
1. Logistic Regression     — 线性基线
2. K-Nearest Neighbors     — 基于实例
3. Decision Tree           — 树模型基线
4. Random Forest           — Bagging 集成
5. Gradient Boosting       — Boosting 集成
6. XGBoost                 — 优化的梯度提升
7. LightGBM                — 直方图梯度提升（大数据友好）
8. Naive Bayes             — 概率模型
9. MLP Classifier          — 神经网络
10. SGD Classifier          — 随机梯度下降线性分类器（大数据友好）

所有模型均支持 n_jobs 并行以优化大数据场景下的计算效率。
"""

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import RANDOM_STATE, N_JOBS


def get_classifiers() -> dict:
    """返回所有分类器字典 {name: (model, param_grid)}

    每个模型根据大数据场景做了配置：
    - n_jobs 并行
    - 合理的默认超参
    - 适合大数据的算法选择（如 SGD、直方图 boosting）
    """
    models = {
        # ── 线性模型 ──
        'logistic_regression': (
            LogisticRegression(
                max_iter=2000, random_state=RANDOM_STATE, n_jobs=N_JOBS
            ),
            {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'saga'],
            }
        ),

        # ── 基于实例 ──
        'knn': (
            KNeighborsClassifier(n_jobs=N_JOBS),
            {
                'n_neighbors': [3, 5, 7, 11, 15, 21],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan'],
            }
        ),

        # ── 树模型基线 ──
        'decision_tree': (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                'max_depth': [5, 10, 15, 20, None],
                'min_samples_split': [2, 5, 10, 20],
                'min_samples_leaf': [1, 2, 5, 10],
                'criterion': ['gini', 'entropy'],
            }
        ),

        # ── Bagging 集成 ──
        # n_jobs=1 避免与 RandomizedSearchCV 的 joblib 并行产生嵌套死锁/内存耗尽
        'random_forest': (
            RandomForestClassifier(
                random_state=RANDOM_STATE, n_jobs=1, warm_start=False,
            ),
            {
                'n_estimators': [100, 200, 500],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2'],
            }
        ),

        # ── Boosting 集成 (sklearn) ──
        'gradient_boosting': (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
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
            XGBClassifier(
                random_state=RANDOM_STATE, n_jobs=1,
                verbosity=0, use_label_encoder=False,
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
        # LightGBM 的 OpenMP 线程池在 fork() 后无法安全初始化
        'lightgbm': (
            LGBMClassifier(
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

        # ── 概率模型 ──
        'naive_bayes': (
            GaussianNB(),
            {
                'var_smoothing': [1e-10, 1e-9, 1e-8, 1e-7, 1e-6],
            }
        ),

        # ── 神经网络 ──
        'mlp': (
            MLPClassifier(
                random_state=RANDOM_STATE, max_iter=1000,
                early_stopping=True, n_iter_no_change=10,
            ),
            {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (200, 100)],
                'activation': ['relu', 'tanh'],
                'alpha': [1e-4, 1e-3, 1e-2],
                'learning_rate_init': [1e-3, 1e-2],
                'batch_size': [64, 128, 256],
            }
        ),

        # ── SGD 线性分类器（大数据友好：支持 partial_fit）──
        'sgd_classifier': (
            SGDClassifier(
                random_state=RANDOM_STATE, n_jobs=N_JOBS,
                max_iter=2000, early_stopping=True,
                loss='log_loss',  # log_loss 支持 predict_proba，用于 ROC-AUC 评估
            ),
            {
                'loss': ['hinge', 'log_loss', 'modified_huber'],
                'penalty': ['l2', 'l1', 'elasticnet'],
                'alpha': [1e-5, 1e-4, 1e-3, 1e-2],
                'learning_rate': ['optimal', 'adaptive'],
            }
        ),
    }

    return models
