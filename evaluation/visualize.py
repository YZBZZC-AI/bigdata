"""可视化模块

生成图表：
- 混淆矩阵热力图
- ROC 曲线对比
- 模型指标对比柱状图
- 特征重要性图
- 预测值 vs 真实值散点图（回归）
- 残差分布图（回归）
- 训练时间对比图
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from config import FIGURES_DIR, FIGURE_DPI, FIGURE_FORMAT
from utils import logger

# 全局样式
# 显式注册中文字体，确保 matplotlib 能找到并优先使用
import matplotlib.font_manager as _fm
_fm.fontManager.addfont('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')

# seaborn 的 set_style/set_palette 先执行（它们会覆盖字体设置）
sns.set_style('whitegrid')
sns.set_palette('Set2')

# 字体设置必须在 seaborn 之后，否则会被 sns.set_style() 重置为 Arial/DejaVu Sans
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['WenQuanYi Zen Hei'],
    'axes.unicode_minus': False,
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': FIGURE_DPI,
    'savefig.dpi': FIGURE_DPI,
    'savefig.bbox': 'tight',
    'savefig.format': FIGURE_FORMAT,
})


def _savefig(fig, name: str):
    path = os.path.join(FIGURES_DIR, f'{name}.{FIGURE_FORMAT}')
    fig.savefig(path)
    plt.close(fig)
    logger.info(f' 图表已保存: {path}')


# ═══════════════════════════════════════════════════════════════
# 分类可视化
# ═══════════════════════════════════════════════════════════════

def plot_confusion_matrices(cm_dict: dict):
    """绘制多个模型的混淆矩阵热力图"""
    n = len(cm_dict)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for ax, (name, cm) in zip(axes, cm_dict.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    cbar=False, square=True)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel('预测')
        ax.set_ylabel('真实')

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle('混淆矩阵对比', fontsize=14, y=1.01)
    fig.tight_layout()
    _savefig(fig, 'confusion_matrices')


def plot_roc_curves(roc_data: dict):
    """绘制多模型 ROC 曲线对比（支持二分类和多分类）

    Parameters
    ----------
    roc_data : {model_name: dict}
        二分类: {'fpr': array, 'tpr': array, 'auc': float, 'binary': True}
        多分类: {'macro_fpr': array, 'macro_tpr': array, 'auc': float,
                 'per_class': [(fpr, tpr, auc, class_label), ...], 'binary': False}
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    model_colors = sns.color_palette('husl', len(roc_data))

    for (name, data), mcolor in zip(roc_data.items(), model_colors):
        if data.get('binary', True):
            ax.plot(data['fpr'], data['tpr'], lw=2, color=mcolor,
                    label=f'{name} (AUC={data["auc"]:.3f})')
        else:
            # 多分类：画 macro-average 粗线 + 各类别细线
            ax.plot(data['macro_fpr'], data['macro_tpr'], lw=2.2, color=mcolor,
                    label=f'{name} macro (AUC={data["auc"]:.3f})', zorder=4)
            for fpr_i, tpr_i, auc_i, cls_label in data.get('per_class', []):
                ax.plot(fpr_i, tpr_i, lw=0.6, color=mcolor, alpha=0.35,
                        label=f'{name} {cls_label} (AUC={auc_i:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4, label='随机 (AUC=0.5)')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel('假阳性率 (FPR)')
    ax.set_ylabel('真阳性率 (TPR)')
    ax.set_title('ROC 曲线对比')
    ax.legend(loc='lower right', fontsize=6.5, framealpha=0.85, ncol=1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, 'roc_curves')


def plot_classification_metrics(summary_df: pd.DataFrame):
    """绘制分类模型指标对比柱状图"""
    metrics = ['准确率', '精确率', '召回率', 'F1分数']
    df_melt = summary_df.melt(
        id_vars=['模型'], value_vars=metrics,
        var_name='指标', value_name='分数'
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=df_melt, x='模型', y='分数', hue='指标', ax=ax)
    ax.set_title('分类模型性能对比')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower right', fontsize=8)
    ax.tick_params(axis='x', rotation=30)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _savefig(fig, 'classification_metrics')


def plot_feature_importance(model, feature_names: list, model_name: str,
                            top_n: int = 20):
    """绘制特征重要性图（适用于树模型、线性模型）"""
    importance = None
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_).flatten() if model.coef_.ndim > 0 else np.abs(model.coef_)

    if importance is None:
        # 尝试从 best_estimator_ 获取
        if hasattr(model, 'best_estimator_'):
            return plot_feature_importance(model.best_estimator_, feature_names,
                                           model_name, top_n)
        logger.warning(f'  [{model_name}] 无法提取特征重要性')
        return

    # 取绝对值并排序
    if len(importance) != len(feature_names):
        logger.warning(f'  特征重要性维度({len(importance)})与特征名({len(feature_names)})不匹配')
        return

    sorted_idx = np.argsort(np.abs(importance))[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(9, 6))
    y_pos = range(len(sorted_idx))
    ax.barh(y_pos, np.abs(importance)[sorted_idx], align='center',
            color=sns.color_palette('viridis', len(sorted_idx)))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in sorted_idx], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('重要性')
    ax.set_title(f'特征重要性 — {model_name}')
    fig.tight_layout()
    _savefig(fig, f'feature_importance_{model_name}')


def plot_classification_scatter(eval_results: list, X_test: np.ndarray,
                                 y_test: np.ndarray, feature_names: list):
    """绘制分类样本的 t-SNE/PCA 降维散点图，标注误分类样本

    选取表现最好的 3 个模型，分别展示预测结果在二维空间中的分布，
    用不同颜色标记真实类别，用 × 标记误分类样本。
    """
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA

    n_samples = X_test.shape[0]
    # 降维：样本过多时抽样
    max_plot_samples = 3000
    if n_samples > max_plot_samples:
        idx = np.random.RandomState(42).choice(n_samples, max_plot_samples, replace=False)
        X_plot = X_test[idx]
        y_plot = np.array(y_test)[idx]
    else:
        X_plot = X_test
        y_plot = np.array(y_test)
        idx = np.arange(n_samples)

    # 降维到 2D
    if X_plot.shape[1] > 50:
        # 先 PCA 到 50 维再 t-SNE
        X_reduced = PCA(n_components=min(50, X_plot.shape[1]), random_state=42).fit_transform(X_plot)
    else:
        X_reduced = X_plot

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X_reduced) - 1))
    X_2d = tsne.fit_transform(X_reduced)

    # 取 top 3 模型
    top_models = [r for r in eval_results[:3] if r.get('y_pred') is not None]
    if not top_models:
        return

    fig, axes = plt.subplots(1, len(top_models), figsize=(6 * len(top_models), 5.5))
    if len(top_models) == 1:
        axes = [axes]

    classes = np.unique(y_plot)
    palette = sns.color_palette('Set2', len(classes))

    for ax, r in zip(axes, top_models):
        y_pred_full = r['y_pred']
        y_pred = y_pred_full[idx] if len(y_pred_full) == n_samples else y_pred_full
        correct = (y_pred == y_plot)

        for ci, cls in enumerate(classes):
            mask = y_plot == cls
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], s=12, alpha=0.5,
                       color=palette[ci], label=f'class {cls}', edgecolors='none')

        # 标注误分类
        mis = ~correct
        if mis.any():
            ax.scatter(X_2d[mis, 0], X_2d[mis, 1], s=36, marker='x',
                       color='red', linewidths=1.5, alpha=0.9, label='误分类')

        ax.set_title(f'{r["model"]}', fontsize=10)
        ax.set_xlabel('t-SNE dim 1')
        ax.set_ylabel('t-SNE dim 2')
        ax.legend(fontsize=6, loc='upper right', markerscale=0.7)
        ax.grid(True, alpha=0.2)

    fig.suptitle('分类样本 t-SNE 降维可视化（× = 误分类）', fontsize=13, y=1.01)
    fig.tight_layout()
    _savefig(fig, 'classification_scatter')


def plot_error_analysis(eval_results: list, y_test: np.ndarray):
    """错误分类分析：每类错误率 + 模型间的混淆模式

    生成两种图：
    1. 各模型每类的错误率柱状图
    2. 表现最好模型的每类 precision/recall/f1 柱状图
    """
    from sklearn.metrics import classification_report

    top_models = [r for r in eval_results[:5] if r.get('y_pred') is not None]
    if not top_models:
        return

    classes = np.unique(y_test)
    n_classes = len(classes)
    class_labels = [str(c) for c in classes]

    # ── 图 1：各模型每类的错误率 ──
    fig1, ax1 = plt.subplots(figsize=(max(8, n_classes * 1.2), 5))
    x = np.arange(n_classes)
    width = 0.8 / len(top_models)

    for i, r in enumerate(top_models):
        y_pred = r['y_pred']
        err_rates = []
        for cls in classes:
            mask = y_test == cls
            if mask.any():
                err = 1 - np.mean(y_pred[mask] == cls)
            else:
                err = np.nan
            err_rates.append(err)
        ax1.bar(x + i * width, err_rates, width, label=r['model'], alpha=0.85)

    ax1.set_xticks(x + width * len(top_models) / 2 - width / 2)
    ax1.set_xticklabels(class_labels)
    ax1.set_ylabel('错误率')
    ax1.set_xlabel('类别')
    ax1.set_title('各类别错误率对比')
    ax1.legend(fontsize=7, ncol=2)
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3, axis='y')
    fig1.tight_layout()
    _savefig(fig1, 'error_by_class')

    # ── 图 2：最佳模型各类别指标 ──
    best = top_models[0]
    try:
        report = classification_report(
            y_test, best['y_pred'], output_dict=True, zero_division=0
        )
        metric_data = {}
        for cls in classes:
            cls_str = str(cls)
            if cls_str in report:
                metric_data[f'class {cls}'] = [
                    report[cls_str]['precision'],
                    report[cls_str]['recall'],
                    report[cls_str]['f1-score'],
                ]

        fig2, ax2 = plt.subplots(figsize=(max(8, n_classes * 1.2), 5))
        x2 = np.arange(len(metric_data))
        w2 = 0.25
        for j, (metric_name, color) in enumerate(
            [('Precision', '#5DADE2'), ('Recall', '#58D68D'), ('F1', '#F4D03F')]
        ):
            vals = [metric_data[k][j] for k in metric_data]
            ax2.bar(x2 + j * w2, vals, w2, label=metric_name, color=color, alpha=0.85)

        ax2.set_xticks(x2 + w2)
        ax2.set_xticklabels(list(metric_data.keys()), fontsize=8)
        ax2.set_ylabel('分数')
        ax2.set_title(f'最佳模型 {best["model"]} 各类别指标')
        ax2.legend(fontsize=8)
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, alpha=0.3, axis='y')
        fig2.tight_layout()
        _savefig(fig2, 'error_analysis_best')
    except Exception as e:
        logger.warning(f'无法生成错误分析图2: {e}')


# ═══════════════════════════════════════════════════════════════
# 回归可视化
# ═══════════════════════════════════════════════════════════════

def plot_regression_predictions(results_list: list):
    """绘制预测值 vs 真实值散点图（每个模型一个子图）"""
    n = len(results_list)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for ax, r in zip(axes, results_list):
        y_test_full = r.get('y_test', [])
        y_pred = r.get('y_pred', [])

        # 抽样以防数据量太大
        sample_size = min(5000, len(y_test_full))
        idx = np.random.RandomState(42).choice(len(y_test_full), sample_size, replace=False)
        y_t = np.array(y_test_full)[idx]
        y_p = np.array(y_pred)[idx]

        ax.scatter(y_t, y_p, alpha=0.3, s=8, edgecolors='none',
                   color=sns.color_palette()[0])
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.7, label='完美预测')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel('真实值')
        ax.set_ylabel('预测值')
        ax.set_title(r['model'], fontsize=10)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle('预测值 vs 真实值', fontsize=14, y=1.01)
    fig.tight_layout()
    _savefig(fig, 'regression_predictions')


def plot_residuals(results_list: list):
    """绘制残差分布图（直方图 + KDE）"""
    n = len(results_list)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for ax, r in zip(axes, results_list):
        residuals = np.array(r.get('y_test', [])) - np.array(r.get('y_pred', []))

        ax.hist(residuals, bins=50, density=True, alpha=0.6,
                color=sns.color_palette()[0], edgecolor='white', linewidth=0.3)
        from scipy import stats
        kde = stats.gaussian_kde(residuals)
        x_range = np.linspace(residuals.min(), residuals.max(), 500)
        ax.plot(x_range, kde(x_range), 'r-', lw=2, alpha=0.8)
        ax.axvline(0, color='k', ls='--', lw=1, alpha=0.5)
        ax.set_xlabel('残差')
        ax.set_ylabel('密度')
        ax.set_title(r['model'], fontsize=10)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle('残差分布', fontsize=14, y=1.01)
    fig.tight_layout()
    _savefig(fig, 'residual_distributions')


def plot_regression_metrics(summary_df: pd.DataFrame):
    """绘制回归模型指标对比柱状图（MSE 单独一个子图，RMSE/MAE 共享另一个）"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 左子图：MSE
    sns.barplot(data=summary_df, x='模型', y='MSE', ax=ax1,
                color=sns.color_palette('Set2')[0])
    ax1.set_title('MSE（越低越好）')
    ax1.tick_params(axis='x', rotation=30)
    ax1.grid(True, alpha=0.3)
    for bar in ax1.patches:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                 f'{bar.get_height():.0f}', ha='center', va='bottom', fontsize=7)

    # 右子图：RMSE + MAE
    df_melt = summary_df.melt(
        id_vars=['模型'], value_vars=['RMSE', 'MAE'],
        var_name='指标', value_name='值'
    )
    sns.barplot(data=df_melt, x='模型', y='值', hue='指标', ax=ax2)
    ax2.set_title('RMSE & MAE（越低越好）')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.tick_params(axis='x', rotation=30)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('回归模型误差对比', fontsize=14, y=1.01)
    fig.tight_layout()
    _savefig(fig, 'regression_metrics')


def plot_training_time(time_dict: dict, title: str = '训练时间对比'):
    """绘制模型训练时间对比图"""
    names = list(time_dict.keys())
    times = list(time_dict.values())

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette('viridis', len(names))
    bars = ax.barh(range(len(names)), times, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('训练时间 (秒)')
    ax.set_title(title)

    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + max(times) * 0.01, bar.get_y() + bar.get_height()/2,
                f'{t:.1f}s', va='center', fontsize=8)

    fig.tight_layout()
    _savefig(fig, 'training_time')


def plot_model_comparison_heatmap(summary_df: pd.DataFrame, task_type: str = 'classification'):
    """绘制模型指标热力图对比"""
    fig, ax = plt.subplots(figsize=(10, max(5, len(summary_df) * 0.6)))

    if task_type == 'classification':
        value_cols = ['准确率', '精确率', '召回率', 'F1分数']
    else:
        value_cols = ['RMSE', 'MAE', 'R²', '解释方差']

    heatmap_data = summary_df.set_index('模型')[value_cols].copy()

    # 统一到 0-1 范围用于颜色映射
    if task_type == 'regression':
        for col in ['RMSE', 'MAE']:
            heatmap_data[col] = 1 - (heatmap_data[col] / heatmap_data[col].max())

    sns.heatmap(
        heatmap_data, annot=True, fmt='.3f', cmap='RdYlGn',
        ax=ax, cbar_kws={'shrink': 0.8}, linewidths=0.5,
        vmin=0, vmax=1,
    )
    ax.set_title(f'{task_type} 模型指标热力图')
    ax.tick_params(axis='y', rotation=0)
    fig.tight_layout()
    _savefig(fig, f'{task_type}_heatmap')
