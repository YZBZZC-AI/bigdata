"""数据加载与预处理模块

支持从 OpenML 下载数据集，并进行标准化预处理流水线：
- 缺失值处理
- 类别特征编码
- 数值特征标准化
- 大数据场景下的分批处理优化
"""

import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import (
    StandardScaler, LabelEncoder, OneHotEncoder, OrdinalEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from config import (
    CLASSIFICATION_DATASET_ID, REGRESSION_DATASET_ID,
    TEST_SIZE, RANDOM_STATE, DATA_DIR,
)
from utils import logger, timer, optimize_for_large_data


def fetch_classification_dataset(dataset_id: int = None):
    """下载分类数据集（默认：Adult Census Income，~48K 样本，二分类）

    Returns
    -------
    X : pd.DataFrame  特征矩阵
    y : pd.Series      标签
    name : str         数据集名称
    """
    if dataset_id is None:
        dataset_id = CLASSIFICATION_DATASET_ID

    logger.info(f'正在从 OpenML 下载分类数据集 (ID={dataset_id}) ...')
    with timer('下载数据集'):
        data = fetch_openml(data_id=dataset_id, as_frame=True, parser='auto')

    X = data.data
    y = data.target
    name = data.details.get('name', f'openml_{dataset_id}')

    # 将二分类标签转为 0/1
    if y.dtype == 'object' or y.dtype.name == 'category':
        y = LabelEncoder().fit_transform(y)

    logger.info(f'分类数据集: {name} | 样本数={len(X):,} | 特征数={X.shape[1]}')
    logger.info(f'类别分布: {pd.Series(y).value_counts().to_dict()}')

    return X, y, name


def fetch_regression_dataset(dataset_id: int = None):
    """下载回归数据集（默认：Brazilian Houses，~10K 样本）

    Returns
    -------
    X : pd.DataFrame  特征矩阵
    y : pd.Series      目标值
    name : str         数据集名称
    """
    if dataset_id is None:
        dataset_id = REGRESSION_DATASET_ID

    logger.info(f'正在从 OpenML 下载回归数据集 (ID={dataset_id}) ...')
    with timer('下载数据集'):
        data = fetch_openml(data_id=dataset_id, as_frame=True, parser='auto')

    X = data.data
    y = data.target
    name = data.details.get('name', f'openml_{dataset_id}')

    if y.dtype == 'object' or y.dtype.name == 'category':
        y = pd.to_numeric(y, errors='coerce')
    y = y.astype(float)

    logger.info(f'回归数据集: {name} | 样本数={len(X):,} | 特征数={X.shape[1]}')
    logger.info(f'目标统计: mean={y.mean():.4f}, std={y.std():.4f}, '
                f'min={y.min():.4f}, max={y.max():.4f}')

    return X, y, name


def identify_column_types(X: pd.DataFrame) -> tuple:
    """自动识别特征类型

    Returns
    -------
    num_cols : list  数值型列名
    cat_cols : list  类别型列名
    """
    num_cols = []
    cat_cols = []

    for col in X.columns:
        if X[col].dtype in ['int64', 'float64']:
            n_unique = X[col].nunique()
            # 低基数数值列当作类别特征
            if n_unique <= 20 and n_unique / len(X) < 0.01:
                cat_cols.append(col)
            else:
                num_cols.append(col)
        else:
            cat_cols.append(col)

    logger.info(f'数值型特征: {len(num_cols)} 个, 类别型特征: {len(cat_cols)} 个')
    return num_cols, cat_cols


def build_preprocessing_pipeline(num_cols: list, cat_cols: list):
    """构建数据预处理流水线

    - 数值特征: 中位数填充 + 标准化
    - 类别特征: 众数填充 + OrdinalEncoder（处理高基数类别）
    """
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols),
    ], remainder='drop', n_jobs=-1)

    return preprocessor


def preprocess_data(X: pd.DataFrame, y: pd.Series, task_type: str = 'classification'):
    """完整的数据预处理流程

    1. 识别特征类型
    2. 构建预处理流水线
    3. 拟合变换
    4. 划分训练/测试集
    5. 大数据优化建议

    Returns
    -------
    dict with keys:
        X_train, X_test, y_train, y_test : 划分后的数据
        preprocessor : ColumnTransformer
        feature_names : 预处理后的特征名
        bigdata_suggestions : 大数据优化建议
    """
    num_cols, cat_cols = identify_column_types(X)

    preprocessor = build_preprocessing_pipeline(num_cols, cat_cols)

    logger.info('正在进行数据预处理 ...')
    with timer('预处理'):
        X_processed = preprocessor.fit_transform(X, y)

    # 生成特征名
    feature_names = (
        [f'num_{c}' for c in num_cols] +
        [f'cat_{c}' for c in cat_cols]
    )

    # 划分训练/测试集
    if task_type == 'classification':
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

    logger.info(f'训练集: {X_train.shape[0]:,} 样本, 测试集: {X_test.shape[0]:,} 样本')

    # 大数据优化建议
    suggestions = optimize_for_large_data(X, y)

    return {
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': feature_names,
        'num_cols': num_cols, 'cat_cols': cat_cols,
        'bigdata_suggestions': suggestions,
    }
