"""超参数调优模块

支持：
- GridSearchCV: 穷举网格搜索
- RandomizedSearchCV: 随机搜索（大数据场景推荐，效率高 10-100 倍）
- 交叉验证评估
- 最佳模型保存与返回
"""

import numpy as np
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold,
)
from sklearn.exceptions import NotFittedError

from config import (
    TUNING_METHOD, N_ITER_RANDOM_SEARCH, TUNING_CV, TUNING_SCORING_CLF,
    TUNING_SCORING_REG, RANDOM_STATE, N_JOBS,
)
from utils import logger, timer


def tune_model(model, param_grid: dict, X_train: np.ndarray, y_train: np.ndarray,
               task_type: str = 'classification') -> tuple:
    """对单个模型执行超参数调优

    Parameters
    ----------
    model : estimator
    param_grid : dict  超参数搜索空间
    X_train, y_train : 训练数据
    task_type : 'classification' | 'regression'

    Returns
    -------
    best_model : estimator  最佳模型（已拟合）
    best_params : dict      最佳超参数
    best_score : float      最佳交叉验证分数
    """
    if not param_grid:
        logger.info('  无超参搜索空间，直接拟合 ...')
        model.fit(X_train, y_train)
        return model, {}, None

    scoring = TUNING_SCORING_CLF if task_type == 'classification' else TUNING_SCORING_REG

    cv_splitter = (
        StratifiedKFold(n_splits=TUNING_CV, shuffle=True, random_state=RANDOM_STATE)
        if task_type == 'classification'
        else KFold(n_splits=TUNING_CV, shuffle=True, random_state=RANDOM_STATE)
    )

    if TUNING_METHOD == 'grid':
        search = GridSearchCV(
            model, param_grid, scoring=scoring, cv=cv_splitter,
            n_jobs=N_JOBS, verbose=0, return_train_score=False,
        )
    else:
        n_iter = min(N_ITER_RANDOM_SEARCH, _count_combinations(param_grid))
        search = RandomizedSearchCV(
            model, param_grid, n_iter=n_iter, scoring=scoring, cv=cv_splitter,
            n_jobs=N_JOBS, verbose=0, return_train_score=False,
            random_state=RANDOM_STATE,
        )

    logger.info(f'  搜索方式={TUNING_METHOD}, 候选数={_count_combinations(param_grid):,}, '
                f'实际试验={search.n_iter if hasattr(search, "n_iter") else "all"}')

    with timer('超参搜索'):
        search.fit(X_train, y_train)

    logger.info(f'  最佳分数={search.best_score_:.4f}, 最佳参数={search.best_params_}')

    return search.best_estimator_, search.best_params_, search.best_score_


def _count_combinations(param_grid: dict) -> int:
    """计算参数网格的组合总数"""
    total = 1
    for values in param_grid.values():
        total *= len(values)
    return total
