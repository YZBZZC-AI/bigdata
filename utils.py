"""工具函数：计时器、GPU检测、结果保存、大数据优化辅助"""

import time
import sys
import os
import warnings
import logging
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'results', 'pipeline.log')),
    ],
)
logger = logging.getLogger(__name__)


@contextmanager
def timer(name: str = ''):
    """上下文管理器：计时一个代码块"""
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    label = f' [{name}]' if name else ''
    logger.info(f'耗时{label}: {elapsed:.2f}s ({elapsed/60:.1f}min)')


def detect_gpu() -> dict:
    """检测 GPU 可用性（用于大数据场景下的计算加速建议）"""
    info = {'gpu_available': False, 'type': 'CPU', 'details': ''}
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            info['gpu_available'] = True
            info['type'] = 'NVIDIA GPU'
            info['details'] = result.stdout.split('\n')[2] if len(result.stdout.split('\n')) > 2 else ''
            logger.info(f'检测到 GPU: {info["details"]}')
    except Exception:
        pass

    try:
        import cupy
        info['cupy'] = cupy.__version__
    except ImportError:
        info['cupy'] = None

    try:
        import cuml
        info['cuml'] = cuml.__version__
    except ImportError:
        info['cuml'] = None

    return info


def optimize_for_large_data(X: pd.DataFrame, y: pd.Series) -> dict:
    """针对大数据场景提出优化建议"""
    n_samples, n_features = X.shape
    memory_mb = X.memory_usage(deep=True).sum() / 1024**2

    suggestions = {
        'n_samples': n_samples,
        'n_features': n_features,
        'memory_mb': round(memory_mb, 2),
        'recommendations': [],
    }

    if n_samples > 100_000:
        suggestions['recommendations'].append(
            '样本量 > 10万：建议使用 LightGBM/XGBoost（直方图算法）+ n_jobs 并行'
        )
    if n_features > 100:
        suggestions['recommendations'].append(
            '特征数 > 100：建议先做特征选择（如 mutual_info 或 permutation importance 筛选）'
        )
    if memory_mb > 500:
        suggestions['recommendations'].append(
            '内存占用 > 500MB：建议使用分批读取（chunked read）或增量训练（partial_fit）'
        )
    if n_samples > 50_000:
        suggestions['recommendations'].append(
            '超参调优建议使用 RandomizedSearchCV（比 GridSearch 效率高 10-100 倍）'
        )

    return suggestions


def save_dataframe(df: pd.DataFrame, filename: str, subdir: str = 'reports'):
    """保存 DataFrame 为 CSV"""
    path = os.path.join(os.path.dirname(__file__), 'results', subdir, filename)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    logger.info(f'结果已保存: {path}')
    return path


def timestamp() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')
