"""SHAP-based attribution and explanation artefacts."""

from src.explainability.explainer import (
    DEFAULT_TOP_K,
    GlobalImportance,
    LocalExplanation,
    compute_shap_values,
    global_importance_from_shap,
    local_explanations,
    save_summary_plot,
    shap_available,
)

__all__ = [
    "DEFAULT_TOP_K",
    "GlobalImportance",
    "LocalExplanation",
    "compute_shap_values",
    "global_importance_from_shap",
    "local_explanations",
    "save_summary_plot",
    "shap_available",
]
