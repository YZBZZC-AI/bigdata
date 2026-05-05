#!/usr/bin/env python3
"""
课程作业三：有监督学习在大数据分析中的应用与评估
═══════════════════════════════════════════════════════════

完整流水线：
  1. 数据加载与预处理
  2. 分类任务：10 种算法训练 → 调优 → 交叉验证 → 评估 → 可视化
  3. 回归任务：10 种算法训练 → 调优 → 交叉验证 → 评估 → 可视化
  4. 生成汇总报告

运行:
  python main.py [--skip-tuning] [--task classification|regression|all]
"""

import sys
import time
import traceback
import argparse
import numpy as np
import pandas as pd

from config import (
    ENABLED_CLASSIFIERS, ENABLED_REGRESSORS,
    RANDOM_STATE, N_JOBS,
    REPORTS_DIR, FIGURES_DIR,
)
from utils import logger, timer, detect_gpu, save_dataframe
from data.dataset import (
    fetch_classification_dataset, fetch_regression_dataset,
    preprocess_data,
)
from models.classifiers import get_classifiers
from models.regressors import get_regressors
from models.tuner import tune_model
from evaluation.metrics import (
    evaluate_classifier, cross_validate_classifier,
    evaluate_regressor, cross_validate_regressor,
    generate_classification_summary, generate_regression_summary,
)
from evaluation.visualize import (
    plot_confusion_matrices, plot_roc_curves,
    plot_classification_metrics, plot_feature_importance,
    plot_classification_scatter, plot_error_analysis,
    plot_regression_predictions, plot_residuals,
    plot_regression_metrics, plot_training_time,
    plot_model_comparison_heatmap,
)


# ═══════════════════════════════════════════════════════════════
# 分类流水线
# ═══════════════════════════════════════════════════════════════

def run_classification_pipeline(skip_tuning: bool = False):
    """运行分类任务的完整流水线"""
    print('\n' + '=' * 70)
    print('  第一部分：分类任务')
    print('=' * 70)

    # 1. 加载数据
    logger.info('步骤 1/5: 加载分类数据集 ...')
    X, y, dataset_name = fetch_classification_dataset()
    data = preprocess_data(X, y, task_type='classification')

    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    feature_names = data['feature_names']

    suggestions = data['bigdata_suggestions']
    logger.info(f'大数据优化建议: {suggestions["recommendations"]}')

    # 2. 获取模型
    classifiers = get_classifiers()
    clf_names = [n for n in ENABLED_CLASSIFIERS if n in classifiers]
    logger.info(f'步骤 2/5: 启用 {len(clf_names)} 种分类算法: {clf_names}')

    # 3. 训练 + 调优 + 评估
    logger.info('步骤 3/5: 训练、调优与评估 ...')
    eval_results = []
    cv_results_list = []
    training_times = {}
    roc_data = {}
    cm_data = {}

    for name in clf_names:
        model, param_grid = classifiers[name]
        logger.info(f'\n{"─"*50}\n  训练: {name}')

        try:
            t0 = time.perf_counter()
            if not skip_tuning and param_grid:
                best_model, best_params, best_cv_score = tune_model(
                    model, param_grid, X_train, y_train,
                    task_type='classification',
                )
            else:
                logger.info('  跳过调优，直接拟合 ...')
                model.fit(X_train, y_train)
                best_model, best_params, best_cv_score = model, {}, None
            train_time = time.perf_counter() - t0
            training_times[name] = train_time

            eval_res = evaluate_classifier(
                best_model, X_test, y_test,
                X_train=X_train, y_train=y_train,
                model_name=name,
            )
            eval_res['train_time_s'] = round(train_time, 2)
            eval_res['best_params'] = best_params
            eval_res['best_cv_score'] = best_cv_score
            eval_results.append(eval_res)
            cm_data[name] = eval_res['confusion_matrix']

            # ROC 数据（二分类和多分类均支持）
            n_classes = len(np.unique(y_test))
            if hasattr(best_model, 'predict_proba'):
                from sklearn.metrics import roc_curve, auc as auc_fn, roc_auc_score
                from sklearn.preprocessing import label_binarize
                y_proba = best_model.predict_proba(X_test)
                if n_classes == 2:
                    fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                    roc_auc_val = auc_fn(fpr, tpr)
                    roc_data[name] = {
                        'fpr': fpr, 'tpr': tpr, 'auc': roc_auc_val,
                        'binary': True,
                    }
                else:
                    # 多分类：每类 one-vs-rest + macro-average
                    y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))
                    per_class = []
                    all_fpr = np.linspace(0, 1, 200)
                    mean_tpr = np.zeros_like(all_fpr)
                    for i in range(n_classes):
                        fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
                        auc_i = auc_fn(fpr_i, tpr_i)
                        per_class.append((fpr_i, tpr_i, auc_i, f'class{i}'))
                        mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
                    mean_tpr /= n_classes
                    macro_auc = roc_auc_score(y_test, y_proba,
                                              multi_class='ovr', average='macro')
                    roc_data[name] = {
                        'macro_fpr': all_fpr, 'macro_tpr': mean_tpr,
                        'auc': macro_auc, 'per_class': per_class,
                        'binary': False, 'n_classes': n_classes,
                    }

            logger.info(f'  执行 {name} 交叉验证 ...')
            cv_res = cross_validate_classifier(
                best_model, np.vstack([X_train, X_test]),
                np.hstack([y_train, y_test]),
                model_name=name,
            )
            cv_res['best_params'] = best_params
            cv_results_list.append(cv_res)

        except Exception as e:
            logger.error(f'  [{name}] 训练失败: {e}')
            logger.debug(traceback.format_exc())

    # 4. 生成汇总
    logger.info('\n步骤 4/5: 生成汇总报告 ...')
    summary_df = generate_classification_summary(eval_results)
    save_dataframe(summary_df, 'classification_summary.csv')
    cv_summary_df = pd.DataFrame(cv_results_list)
    save_dataframe(cv_summary_df, 'classification_cv_summary.csv')

    print('\n' + '─' * 60)
    print('分类模型性能汇总（测试集）:')
    print(summary_df.to_string(index=False))

    # 5. 可视化
    logger.info('步骤 5/5: 生成可视化图表 ...')
    if cm_data:
        plot_confusion_matrices(cm_data)
    if roc_data:
        plot_roc_curves(roc_data)
    plot_classification_metrics(summary_df)
    plot_model_comparison_heatmap(summary_df, 'classification')
    plot_training_time(training_times, '分类模型训练时间对比')
    plot_classification_scatter(eval_results, X_test, y_test, feature_names)
    plot_error_analysis(eval_results, y_test)

    # 特征重要性（取表现最好的 3 个模型）
    top_models = summary_df.head(3)['模型'].tolist()
    for name in top_models:
        for r in eval_results:
            if r['model'] == name:
                model_obj, _ = classifiers[name]
                try:
                    model_obj.fit(X_train, y_train)
                    plot_feature_importance(model_obj, feature_names, name)
                except Exception as e:
                    logger.warning(f'  无法为 {name} 绘制特征重要性: {e}')

    return eval_results, summary_df


# ═══════════════════════════════════════════════════════════════
# 回归流水线
# ═══════════════════════════════════════════════════════════════

def run_regression_pipeline(skip_tuning: bool = False):
    """运行回归任务的完整流水线"""
    print('\n' + '=' * 70)
    print('  第二部分：回归任务')
    print('=' * 70)

    # 1. 加载数据
    logger.info('步骤 1/5: 加载回归数据集 ...')
    X, y, dataset_name = fetch_regression_dataset()
    data = preprocess_data(X, y, task_type='regression')

    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']
    feature_names = data['feature_names']

    suggestions = data['bigdata_suggestions']
    logger.info(f'大数据优化建议: {suggestions["recommendations"]}')

    # 2. 获取模型
    regressors = get_regressors()
    reg_names = [n for n in ENABLED_REGRESSORS if n in regressors]
    logger.info(f'步骤 2/5: 启用 {len(reg_names)} 种回归算法: {reg_names}')

    # 3. 训练 + 调优 + 评估
    logger.info('步骤 3/5: 训练、调优与评估 ...')
    eval_results = []
    cv_results_list = []
    training_times = {}

    for name in reg_names:
        model, param_grid = regressors[name]
        logger.info(f'\n{"─"*50}\n  训练: {name}')

        try:
            t0 = time.perf_counter()
            if not skip_tuning and param_grid:
                best_model, best_params, best_cv_score = tune_model(
                    model, param_grid, X_train, y_train,
                    task_type='regression',
                )
            else:
                logger.info('  跳过调优，直接拟合 ...')
                model.fit(X_train, y_train)
                best_model, best_params, best_cv_score = model, {}, None
            train_time = time.perf_counter() - t0
            training_times[name] = train_time

            eval_res = evaluate_regressor(
                best_model, X_test, y_test,
                X_train=X_train, y_train=y_train,
                model_name=name,
            )
            eval_res['train_time_s'] = round(train_time, 2)
            eval_res['best_params'] = best_params
            eval_res['best_cv_score'] = best_cv_score
            eval_res['y_test'] = y_test
            eval_results.append(eval_res)

            logger.info(f'  执行 {name} 交叉验证 ...')
            cv_res = cross_validate_regressor(
                best_model, np.vstack([X_train, X_test]),
                np.hstack([y_train, y_test]),
                model_name=name,
            )
            cv_res['best_params'] = best_params
            cv_results_list.append(cv_res)

        except Exception as e:
            logger.error(f'  [{name}] 训练失败: {e}')
            logger.debug(traceback.format_exc())

    # 4. 生成汇总
    logger.info('\n步骤 4/5: 生成汇总报告 ...')
    summary_df = generate_regression_summary(eval_results)
    save_dataframe(summary_df, 'regression_summary.csv')
    cv_summary_df = pd.DataFrame(cv_results_list)
    save_dataframe(cv_summary_df, 'regression_cv_summary.csv')

    print('\n' + '─' * 60)
    print('回归模型性能汇总（测试集）:')
    print(summary_df.to_string(index=False))

    # 5. 可视化
    logger.info('步骤 5/5: 生成可视化图表 ...')
    plot_regression_predictions(eval_results)
    plot_residuals(eval_results)
    plot_regression_metrics(summary_df)
    plot_model_comparison_heatmap(summary_df, 'regression')
    plot_training_time(training_times, '回归模型训练时间对比')

    top_models = summary_df.head(3)['模型'].tolist()
    for name in top_models:
        model_obj, _ = regressors[name]
        try:
            model_obj.fit(X_train, y_train)
            plot_feature_importance(model_obj, feature_names, name)
        except Exception as e:
            logger.warning(f'  无法为 {name} 绘制特征重要性: {e}')

    return eval_results, summary_df


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='有监督学习在大数据分析中的应用与评估'
    )
    parser.add_argument(
        '--skip-tuning', action='store_true',
        help='跳过超参数调优（加速运行）'
    )
    parser.add_argument(
        '--task', choices=['classification', 'regression', 'all'],
        default='all', help='运行的任务类型（默认 all）'
    )
    args = parser.parse_args()

    print('\n' + '█' * 70)
    print('  课程作业三：有监督学习在大数据分析中的应用与评估')
    print('█' * 70)

    gpu_info = detect_gpu()
    logger.info(f'计算设备: {gpu_info["type"]}')
    logger.info(f'CPU 并行核心数: {N_JOBS}')
    logger.info(f'超参调优: {"跳过" if args.skip_tuning else "启用"}')

    total_start = time.perf_counter()

    if args.task in ('classification', 'all'):
        with timer('分类任务总耗时'):
            run_classification_pipeline(skip_tuning=args.skip_tuning)

    if args.task in ('regression', 'all'):
        with timer('回归任务总耗时'):
            run_regression_pipeline(skip_tuning=args.skip_tuning)

    total_time = time.perf_counter() - total_start
    print('\n' + '=' * 70)
    print(f'  全部完成！总耗时: {total_time:.1f}s ({total_time/60:.1f}min)')
    print(f'  结果图表: {FIGURES_DIR}/')
    print(f'  结果报告: {REPORTS_DIR}/')
    print(f'  日志文件: results/pipeline.log')
    print('=' * 70)


if __name__ == '__main__':
    main()
