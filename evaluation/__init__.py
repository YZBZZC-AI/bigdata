"""评估模块"""
from .metrics import (
    evaluate_classifier, evaluate_regressor,
    cross_validate_classifier, cross_validate_regressor,
    generate_classification_summary, generate_regression_summary,
)
from .visualize import (
    plot_confusion_matrices, plot_roc_curves,
    plot_classification_metrics, plot_feature_importance,
    plot_classification_scatter, plot_error_analysis,
    plot_regression_predictions, plot_residuals,
    plot_regression_metrics, plot_training_time,
    plot_model_comparison_heatmap,
)
