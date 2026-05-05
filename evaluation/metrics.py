"""模型评估指标模块

分类指标:
  - Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - 混淆矩阵
  - 分类报告（per-class）

回归指标:
  - MSE, RMSE, MAE, R²
  - 解释方差分数
  - 最大误差

交叉验证:
  - StratifiedKFold / KFold 交叉验证
  - 多指标汇总
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score, max_error,
)
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.exceptions import NotFittedError

from config import CV_FOLDS, RANDOM_STATE, N_JOBS
from utils import logger, timer


# ═══════════════════════════════════════════════════════════════
# 分类评估
# ═══════════════════════════════════════════════════════════════

def evaluate_classifier(model, X_test: np.ndarray, y_test: np.ndarray,
                        X_train: np.ndarray = None, y_train: np.ndarray = None,
                        model_name: str = '') -> dict:
    """评估一个分类器的全部指标

    Returns
    -------
    dict with keys:
        accuracy, precision, recall, f1, roc_auc, confusion_matrix,
        train_accuracy, test_accuracy
    """
    y_pred = model.predict(X_test)

    # 基本指标
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # ROC-AUC
    n_classes = len(np.unique(y_test))
    try:
        if n_classes == 2:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)[:, 1]
                auc = roc_auc_score(y_test, y_proba)
            else:
                y_scores = model.decision_function(X_test) if hasattr(model, 'decision_function') else y_pred
                auc = roc_auc_score(y_test, y_scores)
        else:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)
                auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
            else:
                auc = np.nan
    except Exception:
        auc = np.nan

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)

    # 训练集准确率（检测过拟合）
    train_acc = np.nan
    if X_train is not None and y_train is not None:
        train_acc = accuracy_score(y_train, model.predict(X_train))

    results = {
        'model': model_name,
        'accuracy': round(acc, 4),
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4),
        'roc_auc': round(auc, 4) if not np.isnan(auc) else 'N/A',
        'confusion_matrix': cm,
        'train_accuracy': round(train_acc, 4),
        'test_accuracy': round(acc, 4),
        'y_pred': y_pred,
    }

    logger.info(f'  [{model_name}] Acc={acc:.4f} | Prec={prec:.4f} | '
                f'Rec={rec:.4f} | F1={f1:.4f} | AUC={auc:.4f}')

    return results


def cross_validate_classifier(model, X: np.ndarray, y: np.ndarray,
                              model_name: str = '') -> dict:
    """对分类器执行交叉验证并返回各折指标统计"""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ['accuracy', 'precision_weighted', 'recall_weighted',
               'f1_weighted', 'roc_auc_ovr']

    with timer(f'交叉验证 [{model_name}]'):
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring,
            n_jobs=N_JOBS, return_train_score=False,
        )

    cv_results = {
        'model': model_name,
        'cv_accuracy_mean': scores['test_accuracy'].mean(),
        'cv_accuracy_std': scores['test_accuracy'].std(),
        'cv_precision_mean': scores['test_precision_weighted'].mean(),
        'cv_precision_std': scores['test_precision_weighted'].std(),
        'cv_recall_mean': scores['test_recall_weighted'].mean(),
        'cv_recall_std': scores['test_recall_weighted'].std(),
        'cv_f1_mean': scores['test_f1_weighted'].mean(),
        'cv_f1_std': scores['test_f1_weighted'].std(),
        'cv_auc_mean': scores['test_roc_auc_ovr'].mean(),
        'cv_auc_std': scores['test_roc_auc_ovr'].std(),
    }

    logger.info(f'  [{model_name}] CV F1={cv_results["cv_f1_mean"]:.4f} '
                f'±{cv_results["cv_f1_std"]:.4f}')

    return cv_results


# ═══════════════════════════════════════════════════════════════
# 回归评估
# ═══════════════════════════════════════════════════════════════

def evaluate_regressor(model, X_test: np.ndarray, y_test: np.ndarray,
                       X_train: np.ndarray = None, y_train: np.ndarray = None,
                       model_name: str = '') -> dict:
    """评估一个回归器的全部指标

    Returns
    -------
    dict with keys: mse, rmse, mae, r2, explained_variance, max_error
    """
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    evs = explained_variance_score(y_test, y_pred)
    me = max_error(y_test, y_pred)

    train_r2 = np.nan
    if X_train is not None and y_train is not None:
        train_r2 = r2_score(y_train, model.predict(X_train))

    results = {
        'model': model_name,
        'mse': round(mse, 4),
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'r2': round(r2, 4),
        'explained_variance': round(evs, 4),
        'max_error': round(me, 4),
        'train_r2': round(train_r2, 4),
        'test_r2': round(r2, 4),
        'y_pred': y_pred,
    }

    logger.info(f'  [{model_name}] RMSE={rmse:.4f} | MAE={mae:.4f} | '
                f'R²={r2:.4f} | MaxErr={me:.4f}')

    return results


def cross_validate_regressor(model, X: np.ndarray, y: np.ndarray,
                             model_name: str = '') -> dict:
    """对回归器执行交叉验证并返回各折指标统计"""
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2',
               'explained_variance']

    with timer(f'交叉验证 [{model_name}]'):
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring,
            n_jobs=N_JOBS, return_train_score=False,
        )

    cv_results = {
        'model': model_name,
        'cv_rmse_mean': np.sqrt(-scores['test_neg_mean_squared_error'].mean()),
        'cv_rmse_std': np.sqrt(-scores['test_neg_mean_squared_error']).std(),
        'cv_mae_mean': -scores['test_neg_mean_absolute_error'].mean(),
        'cv_mae_std': scores['test_neg_mean_absolute_error'].std(),
        'cv_r2_mean': scores['test_r2'].mean(),
        'cv_r2_std': scores['test_r2'].std(),
    }

    logger.info(f'  [{model_name}] CV R²={cv_results["cv_r2_mean"]:.4f} '
                f'±{cv_results["cv_r2_std"]:.4f}')

    return cv_results


# ═══════════════════════════════════════════════════════════════
# 汇总
# ═══════════════════════════════════════════════════════════════

def generate_classification_summary(results_list: list) -> pd.DataFrame:
    """生成分类模型汇总对比表"""
    rows = []
    for r in results_list:
        rows.append({
            '模型': r['model'],
            '准确率': r['accuracy'],
            '精确率': r['precision'],
            '召回率': r['recall'],
            'F1分数': r['f1_score'],
            'ROC-AUC': r['roc_auc'],
            '训练准确率': r.get('train_accuracy', 'N/A'),
        })
    df = pd.DataFrame(rows)
    df = df.sort_values('F1分数', ascending=False).reset_index(drop=True)
    return df


def generate_regression_summary(results_list: list) -> pd.DataFrame:
    """生成回归模型汇总对比表"""
    rows = []
    for r in results_list:
        rows.append({
            '模型': r['model'],
            'MSE': r['mse'],
            'RMSE': r['rmse'],
            'MAE': r['mae'],
            'R²': r['r2'],
            '解释方差': r['explained_variance'],
            '最大误差': r['max_error'],
        })
    df = pd.DataFrame(rows)
    df = df.sort_values('R²', ascending=False).reset_index(drop=True)
    return df
