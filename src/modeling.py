"""Train, tune, and evaluate logistic regression and random forest models.

Run from anywhere:
    python src/modeling.py

The deduplicated sample (n=12,205) is used. A stratified 80/20 train/test split
is fixed before any model fitting. Model tuning uses 5-fold stratified CV on the
training set only; the test set is evaluated once for final reporting. Threshold
selection is performed on out-of-fold training predictions, not on the test set.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_shoppers_intention_dedup.csv"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Revenue"
NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]
CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LOG1P_FEATURES = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "PageValues",
]
RAW_NUMERIC_FEATURES = [feature for feature in NUMERIC_FEATURES if feature not in LOG1P_FEATURES]
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
PRIMARY_SCORING = "average_precision"
DEFAULT_THRESHOLD = 0.5
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
RF_SD_TOLERANCE = 1.0

COLORS = {
    "ink": "#264653",
    "positive": "#2A9D8F",
    "negative": "#8D99AE",
    "accent": "#E9C46A",
    "warm": "#E76F51",
    "grid": "#D9E2EC",
    "light": "#F7F9FC",
}


class ModelingError(ValueError):
    """Raised when modelling inputs or experiment configuration are invalid."""


def configure_plotting() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, filename: str) -> None:
    fig.savefig(FIGURE_DIR / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean_feature_names(names: np.ndarray) -> list[str]:
    cleaned: list[str] = []
    for name in names:
        name = str(name)
        for prefix in ("num_log__", "num__", "cat__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        cleaned.append(name)
    return cleaned


def compute_binary_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability)
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


class ExperimentRunner:
    """Hold the fixed split and run tuning/evaluation for each model."""

    def __init__(
        self,
        data: pd.DataFrame,
        target: str = TARGET,
        test_size: float = TEST_SIZE,
        random_state: int = RANDOM_STATE,
        n_splits: int = N_SPLITS,
    ) -> None:
        missing_columns = [column for column in FEATURES + [target] if column not in data.columns]
        if missing_columns:
            raise ModelingError(f"建模数据缺少字段：{missing_columns}")
        if target not in data.columns:
            raise ModelingError(f"缺少目标字段：{target}")
        if data[target].isna().any():
            raise ModelingError("目标字段存在缺失值")
        if not pd.api.types.is_bool_dtype(data[target]):
            raise ModelingError("目标字段必须是布尔类型")
        if data.empty:
            raise ModelingError("建模数据为空")

        self.data = data.copy()
        self.target = target
        self.random_state = random_state
        self.test_size = test_size
        self.n_splits = n_splits
        self.X = self.data[FEATURES].copy()
        self.y = self.data[target].astype(int)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            stratify=self.y,
            random_state=random_state,
        )
        self.cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
        self.fitted: dict[str, GridSearchCV] = {}
        self.oof_probability: dict[str, np.ndarray] = {}
        self.test_probability: dict[str, np.ndarray] = {}
        self.test_predictions: dict[str, np.ndarray] = {}

    def split_summary(self) -> pd.DataFrame:
        rows = []
        for subset_name, y in [("train", self.y_train), ("test", self.y_test)]:
            n = len(y)
            positive = int(y.sum())
            rows.append(
                {
                    "subset": subset_name,
                    "n": n,
                    "positive": positive,
                    "negative": n - positive,
                    "positive_rate": positive / n,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def build_preprocessor(kind: str) -> ColumnTransformer:
        """Build preprocessing for raw LR, log1p LR, or random forest."""
        # For logistic regression, dropping the first level gives each dummy a
        # clear reference category and makes the coefficients easier to interpret.
        # A tree model does not need a reference-category parameterisation.
        categorical_pipeline = Pipeline(
            [
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                        drop="first" if kind in {"lr_raw", "lr_log1p"} else None,
                    ),
                )
            ]
        )
        if kind == "lr_raw":
            numeric_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            return ColumnTransformer(
                [
                    ("num", numeric_pipeline, NUMERIC_FEATURES),
                    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
                ],
                sparse_threshold=0,
            )
        if kind == "lr_log1p":
            raw_numeric_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            log_numeric_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("scaler", StandardScaler()),
                ]
            )
            return ColumnTransformer(
                [
                    ("num", raw_numeric_pipeline, RAW_NUMERIC_FEATURES),
                    ("num_log", log_numeric_pipeline, LOG1P_FEATURES),
                    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
                ],
                sparse_threshold=0,
            )
        if kind == "rf_raw":
            numeric_pipeline = Pipeline(
                [("imputer", SimpleImputer(strategy="median"))]
            )
            return ColumnTransformer(
                [
                    ("num", numeric_pipeline, NUMERIC_FEATURES),
                    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
                ],
                sparse_threshold=0,
            )
        raise ModelingError(f"未知的预处理器类型：{kind}")

    def build_pipeline(self, kind: str, estimator: object) -> Pipeline:
        return Pipeline([("prep", self.build_preprocessor(kind)), ("model", estimator)])

    def tune(self, name: str, pipeline: Pipeline, param_grid: dict[str, list[object]]) -> GridSearchCV:
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=PRIMARY_SCORING,
            cv=self.cv,
            n_jobs=1,
            refit=True,
            return_train_score=True,
            error_score="raise",
        )
        grid.fit(self.X_train, self.y_train)
        self.fitted[name] = grid
        return grid

    def refit_selected(self, name: str, pipeline: Pipeline, params: dict[str, object]) -> GridSearchCV:
        """Refit one explicitly selected candidate on the full training set."""
        selected_grid = GridSearchCV(
            estimator=clone(pipeline),
            param_grid={key: [value] for key, value in params.items()},
            scoring=PRIMARY_SCORING,
            cv=self.cv,
            n_jobs=1,
            refit=True,
            return_train_score=True,
            error_score="raise",
        )
        selected_grid.fit(self.X_train, self.y_train)
        self.fitted[name] = selected_grid
        return selected_grid

    def collect_cv_results(self, name: str) -> pd.DataFrame:
        grid = self.fitted[name]
        cv = grid.cv_results_
        rows: list[dict[str, object]] = []
        for index in range(len(cv["params"])):
            row: dict[str, object] = {
                "model": name,
                "rank": int(cv["rank_test_score"][index]),
                "mean_train_pr_auc": float(cv["mean_train_score"][index]),
                "mean_test_pr_auc": float(cv["mean_test_score"][index]),
                "std_test_pr_auc": float(cv["std_test_score"][index]),
            }
            row.update(cv["params"][index])
            rows.append(row)
        result = pd.DataFrame(rows).sort_values(["rank", "model"]).reset_index(drop=True)
        return result

    def best_params_row(self, name: str) -> dict[str, object]:
        grid = self.fitted[name]
        return {
            "model": name,
            "best_params": json.dumps(grid.best_params_, ensure_ascii=False, sort_keys=True),
            "best_cv_pr_auc": float(grid.best_score_),
            "selected_by_cv_pr_auc": False,
        }

    def make_oof_probability(self, name: str) -> np.ndarray:
        grid = self.fitted[name]
        probability = cross_val_predict(
            grid.best_estimator_,
            self.X_train,
            self.y_train,
            cv=self.cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        self.oof_probability[name] = probability
        return probability

    def make_test_probability(self, name: str) -> np.ndarray:
        grid = self.fitted[name]
        probability = grid.best_estimator_.predict_proba(self.X_test)[:, 1]
        self.test_probability[name] = probability
        self.test_predictions[name] = (probability >= DEFAULT_THRESHOLD).astype(int)
        return probability

    def evaluate_test(self, name: str) -> dict[str, object]:
        probability = self.test_probability.get(name)
        if probability is None:
            probability = self.make_test_probability(name)
        metrics = compute_binary_metrics(self.y_test.to_numpy(), probability, DEFAULT_THRESHOLD)
        metrics.update(
            {
                "model": name,
                "cv_pr_auc_mean": float(self.fitted[name].best_score_),
                "cv_pr_auc_std": float(
                    self.fitted[name].cv_results_["std_test_score"][self.fitted[name].best_index_]
                ),
                "cv_pr_auc_train": float(
                    self.fitted[name].cv_results_["mean_train_score"][self.fitted[name].best_index_]
                ),
            }
        )
        return metrics

    def calibration_report(self, name: str) -> pd.DataFrame:
        probability = self.test_probability[name]
        prediction = self.test_predictions[name]
        report = classification_report(
            self.y_test,
            prediction,
            labels=[0, 1],
            target_names=["未购买 (0)", "购买 (1)"],
            output_dict=True,
            zero_division=0,
        )
        result = pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "label"})
        return result

    def confusion_table(self, name: str) -> pd.DataFrame:
        cm = confusion_matrix(self.y_test, self.test_predictions[name], labels=[0, 1])
        return pd.DataFrame(cm, index=["真实未购买", "真实购买"], columns=["预测未购买", "预测购买"])

    def threshold_analysis(self, name: str) -> tuple[pd.DataFrame, dict[str, object]]:
        probability = self.oof_probability.get(name)
        if probability is None:
            probability = self.make_oof_probability(name)
        y_true = self.y_train.to_numpy()
        rows: list[dict[str, object]] = []
        for threshold in THRESHOLD_GRID:
            metrics = compute_binary_metrics(y_true, probability, float(threshold))
            metrics["model"] = name
            rows.append(metrics)
        table = pd.DataFrame(rows)
        best_index = table["f1"].idxmax()
        best_row = table.loc[best_index].to_dict()
        best_row["model"] = name
        best_row["selected_by"] = "OOF F1 maximum"
        return table, best_row

    def selected_model_by_cv(self) -> str:
        candidates = {name: grid.best_score_ for name, grid in self.fitted.items()}
        return max(candidates, key=candidates.get)


def select_simpler_rf(grid: GridSearchCV, sd_tolerance: float = RF_SD_TOLERANCE) -> dict[str, object]:
    """Select a simpler RF among candidates within one fold-SD of the CV best.

    Simplicity order: shallower max_depth first; for ties, larger min_samples_leaf.
    This prevents choosing an unrestricted tree solely because its CV mean is
    slightly higher while its in-sample PR-AUC is already 1.000.
    """
    cv = grid.cv_results_
    best_index = int(grid.best_index_)
    best_mean = float(cv["mean_test_score"][best_index])
    best_std = float(cv["std_test_score"][best_index])
    lower_bound = best_mean - sd_tolerance * best_std
    candidates: list[tuple[tuple[int, int], int, dict[str, object], float, float, float]] = []
    for index, params in enumerate(cv["params"]):
        mean_score = float(cv["mean_test_score"][index])
        if mean_score + 1e-12 < lower_bound:
            continue
        max_depth = params.get("model__max_depth")
        min_leaf = params.get("model__min_samples_leaf")
        depth_rank = 999 if max_depth is None else int(max_depth)
        leaf_rank = -int(min_leaf) if min_leaf is not None else 0
        # For the same depth and leaf size, prefer the higher CV mean.
        candidates.append(
            (
                (depth_rank, leaf_rank),
                index,
                params,
                mean_score,
                float(cv["std_test_score"][index]),
                float(cv["mean_train_score"][index]),
            )
        )
    if not candidates:
        raise ModelingError("随机森林没有满足简单模型容差的候选，请检查 CV 结果")
    selected = min(candidates, key=lambda item: (item[0], -item[3]))
    _, selected_index, selected_params, selected_mean, selected_std, selected_train = selected
    return {
        "full_grid_best_index": best_index,
        "full_grid_best_params": dict(cv["params"][best_index]),
        "full_grid_best_cv_pr_auc": best_mean,
        "full_grid_best_std": best_std,
        "tolerance_sd": float(sd_tolerance),
        "cv_lower_bound": lower_bound,
        "candidate_count_within_tolerance": len(candidates),
        "selected_index": selected_index,
        "selected_params": selected_params,
        "selected_cv_pr_auc": selected_mean,
        "selected_std": selected_std,
        "selected_train_pr_auc": selected_train,
    }


def load_modeling_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ModelingError(f"找不到建模数据：{path}")
    try:
        data = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise ModelingError(f"读取建模数据失败：{path}") from exc
    if data.empty:
        raise ModelingError("建模数据为空")
    if data[TARGET].isna().any():
        raise ModelingError("目标变量 Revenue 有缺失值")
    return data


def plot_roc_pr_curves(runner: ExperimentRunner, labels: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    ax_roc, ax_pr = axes
    for name, label in labels.items():
        proba = runner.test_probability[name]
        fpr, tpr, _ = roc_curve(runner.y_test, proba)
        roc_auc = roc_auc_score(runner.y_test, proba)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{label}（AUC={roc_auc:.3f}）")
        precision, recall, _ = precision_recall_curve(runner.y_test, proba)
        ap = average_precision_score(runner.y_test, proba)
        ax_pr.step(recall, precision, where="post", linewidth=2, label=f"{label}（AP={ap:.3f}）")
    ax_roc.plot([0, 1], [0, 1], color=COLORS["grid"], linestyle="--", linewidth=1)
    ax_roc.set_xlabel("假阳性率（False Positive Rate）")
    ax_roc.set_ylabel("真阳性率（True Positive Rate）")
    ax_roc.set_title("测试集 ROC 曲线")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    ax_pr.axhline(runner.y_test.mean(), color=COLORS["grid"], linestyle="--", linewidth=1, label=f"正类比例={runner.y_test.mean():.3f}")
    ax_pr.set_xlabel("召回率（Recall）")
    ax_pr.set_ylabel("精确率（Precision）")
    ax_pr.set_title("测试集 Precision–Recall 曲线")
    ax_pr.legend(loc="upper right")
    ax_pr.grid(color=COLORS["grid"], linewidth=0.7, alpha=0.8)
    fig.tight_layout()
    save_figure(fig, "fig9_roc_pr_curves.png")


def plot_confusion_matrices(runner: ExperimentRunner, labels: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    for ax, name in zip(axes, labels):
        cm = confusion_matrix(runner.y_test, runner.test_predictions[name], labels=[0, 1])
        image = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                value = cm[i, j]
                row_rate = value / cm[i].sum() if cm[i].sum() else 0.0
                ax.text(
                    j,
                    i,
                    f"{value:,}\n({row_rate:.1%})",
                    ha="center",
                    va="center",
                    color="white" if value > cm.max() * 0.55 else COLORS["ink"],
                    fontsize=10,
                )
        ax.set_xticks([0, 1], ["预测未购买", "预测购买"])
        ax.set_yticks([0, 1], ["真实未购买", "真实购买"])
        ax.set_title(f"{labels[name]}（阈值 0.5）")
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
    fig.tight_layout()
    save_figure(fig, "fig10_confusion_matrices.png")


def plot_rf_permutation_importance(rf_importance: pd.DataFrame) -> None:
    data = rf_importance.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.barh(data["feature"], data["importance_mean"], xerr=data["importance_std"], color=COLORS["positive"], alpha=0.9)
    ax.set_xlabel("置换后 ROC-AUC 平均下降")
    ax.set_title("随机森林：测试集置换重要性（前 15 个特征）")
    ax.axvline(0, color=COLORS["ink"], linewidth=0.8)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, "fig11_rf_permutation_importance.png")


def plot_lr_coefficients(lr_coef: pd.DataFrame, model_name: str) -> None:
    data = lr_coef.copy()
    data["abs_coef"] = data["coefficient_log_odds"].abs()
    data = data.sort_values("abs_coef", ascending=False).head(15)
    data = data.sort_values("coefficient_log_odds")
    colors = [COLORS["positive"] if value >= 0 else COLORS["warm"] for value in data["coefficient_log_odds"]]
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    ax.barh(data["display_feature"], data["coefficient_log_odds"], color=colors, alpha=0.9)
    ax.axvline(0, color=COLORS["ink"], linewidth=0.8)
    ax.set_xlabel("标准化逻辑回归系数（log-odds）")
    ax.set_title("逻辑回归：系数绝对值前 15 的特征")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, "fig12_lr_coefficients.png")


def plot_threshold_curves(threshold_tables: dict[str, pd.DataFrame], labels: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for ax, name in zip(axes, labels):
        table = threshold_tables[name]
        ax.plot(table["threshold"], table["precision"] * 100, label="Precision", color=COLORS["positive"], linewidth=1.8)
        ax.plot(table["threshold"], table["recall"] * 100, label="Recall", color=COLORS["warm"], linewidth=1.8)
        ax.plot(table["threshold"], table["f1"] * 100, label="F1", color=COLORS["ink"], linewidth=2.1)
        best = table.loc[table["f1"].idxmax()]
        ax.axvline(best["threshold"], color=COLORS["negative"], linestyle="--", linewidth=1)
        ax.text(best["threshold"] + 0.02, 5, f"最佳 F1 阈值\n{best['threshold']:.2f}", fontsize=8.5, color=COLORS["ink"])
        ax.set_xlim(0.05, 0.95)
        ax.set_ylim(0, 102)
        ax.set_xlabel("分类阈值")
        ax.set_ylabel("指标值 (%)")
        ax.set_title(f"{labels[name]}：阈值与指标（OOF 训练集）")
        ax.legend(loc="best")
        ax.grid(color=COLORS["grid"], linewidth=0.7)
    fig.tight_layout()
    save_figure(fig, "fig13_threshold_curves.png")


def error_summary_by(runner: ExperimentRunner, model_name: str, group_column: str) -> pd.DataFrame:
    prediction = runner.test_predictions[model_name]
    frame = runner.X_test[[group_column]].copy()
    frame["y_true"] = runner.y_test.to_numpy()
    frame["prediction"] = prediction
    frame["error"] = (frame["y_true"] != frame["prediction"]).astype(int)
    frame["false_negative"] = ((frame["y_true"] == 1) & (frame["prediction"] == 0)).astype(int)
    frame["false_positive"] = ((frame["y_true"] == 0) & (frame["prediction"] == 1)).astype(int)
    grouped = (
        frame.groupby(group_column)
        .agg(
            n=("error", "size"),
            errors=("error", "sum"),
            false_negative=("false_negative", "sum"),
            false_positive=("false_positive", "sum"),
            error_rate=("error", "mean"),
        )
        .reset_index()
        .sort_values("error_rate", ascending=False)
    )
    return grouped


def write_metadata(
    runner: ExperimentRunner,
    best_params: pd.DataFrame,
    selected_model: str,
    rf_selection: dict[str, object],
) -> None:
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_path": str(DATA_PATH),
        "data_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest().upper(),
        "target": TARGET,
        "features": FEATURES,
        "log1p_features": LOG1P_FEATURES,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "cv": {"n_splits": N_SPLITS, "shuffle": True, "stratified": True, "random_state": RANDOM_STATE},
        "tuning_scoring": PRIMARY_SCORING,
        "default_threshold": DEFAULT_THRESHOLD,
        "threshold_selection": "Maximize F1 on out-of-fold training predictions (OOF); test set never used for threshold tuning.",
        "rf_simplification_selection": {
            "rule": (
                "select the simplest RF (smaller max_depth, then larger min_samples_leaf) "
                "whose CV PR-AUC is within one fold-SD of the full-grid best"
            ),
            "full_grid_best_params": rf_selection["full_grid_best_params"],
            "full_grid_best_cv_pr_auc": rf_selection["full_grid_best_cv_pr_auc"],
            "full_grid_best_std": rf_selection["full_grid_best_std"],
            "tolerance_sd": rf_selection["tolerance_sd"],
            "cv_lower_bound": rf_selection["cv_lower_bound"],
            "selected_params": rf_selection["selected_params"],
            "selected_cv_pr_auc": rf_selection["selected_cv_pr_auc"],
            "selected_std": rf_selection["selected_std"],
            "selected_train_pr_auc": rf_selection["selected_train_pr_auc"],
            "candidate_count_within_tolerance": rf_selection["candidate_count_within_tolerance"],
        },
        "models": {
            name: {
                "best_params": json.loads(row["best_params"]),
                "best_cv_pr_auc": float(row["best_cv_pr_auc"]),
            }
            for name, row in best_params.set_index("model").iterrows()
        },
        "selected_model_by_cv_pr_auc": selected_model,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    (PROJECT_ROOT / "outputs" / "modeling_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    configure_plotting()
    # Rare category levels can be absent from a training fold; OneHotEncoder
    # intentionally maps them to all zeros, so this warning is expected.
    warnings.filterwarnings(
        "ignore",
        message="Found unknown categories",
        category=UserWarning,
        module="sklearn.preprocessing._encoders",
    )
    data = load_modeling_data(DATA_PATH)
    runner = ExperimentRunner(data)
    split_summary = runner.split_summary()
    split_summary.to_csv(TABLE_DIR / "split_summary.csv", index=False, encoding="utf-8-sig")

    models: dict[str, dict[str, object]] = {
        "lr_raw": {
            "label": "逻辑回归（原始特征）",
            "kind": "lr_raw",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "grid": {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        },
        "lr_log1p": {
            "label": "逻辑回归（log1p）",
            "kind": "lr_log1p",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "grid": {"model__C": [0.01, 0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        },
        "rf": {
            "label": "随机森林（简单模型优先）",
            "kind": "rf_raw",
            "estimator": RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=1,
                class_weight="balanced",
            ),
            "grid": {
                "model__max_depth": [8, 16, None],
                "model__min_samples_leaf": [1, 5],
            },
        },
    }

    cv_results_frames: list[pd.DataFrame] = []
    pipelines: dict[str, Pipeline] = {}
    for name, config in models.items():
        pipeline = runner.build_pipeline(config["kind"], config["estimator"])
        pipelines[name] = pipeline
        runner.tune(name, pipeline, config["grid"])
        cv_results_frames.append(runner.collect_cv_results(name))

    cv_results = pd.concat(cv_results_frames, ignore_index=True)
    cv_results.to_csv(TABLE_DIR / "model_cv_results.csv", index=False, encoding="utf-8-sig")

    # Full RF grid best is kept in the CV results table for transparency. For
    # the final RF we apply the pre-declared simpler-model rule instead of
    # selecting an unrestricted tree just because its CV mean is slightly higher.
    rf_selection = select_simpler_rf(runner.fitted["rf"])
    rf_selection_table = pd.DataFrame(
        [
            {
                "rule": (
                    "within (best CV PR-AUC - 1.0 * fold SD); "
                    "prefer smaller max_depth, then larger min_samples_leaf"
                ),
                "full_grid_best_params": json.dumps(
                    rf_selection["full_grid_best_params"], ensure_ascii=False, sort_keys=True
                ),
                "full_grid_best_cv_pr_auc": rf_selection["full_grid_best_cv_pr_auc"],
                "full_grid_best_fold_sd": rf_selection["full_grid_best_std"],
                "cv_lower_bound": rf_selection["cv_lower_bound"],
                "candidate_count_within_tolerance": rf_selection["candidate_count_within_tolerance"],
                "selected_params": json.dumps(
                    rf_selection["selected_params"], ensure_ascii=False, sort_keys=True
                ),
                "selected_cv_pr_auc": rf_selection["selected_cv_pr_auc"],
                "selected_fold_sd": rf_selection["selected_std"],
                "selected_train_pr_auc": rf_selection["selected_train_pr_auc"],
            }
        ]
    )
    rf_selection_table.to_csv(
        TABLE_DIR / "rf_simplification_selection.csv", index=False, encoding="utf-8-sig"
    )
    runner.refit_selected("rf", pipelines["rf"], rf_selection["selected_params"])

    best_param_rows = [runner.best_params_row(name) for name in models]
    for name in models:
        runner.make_oof_probability(name)
        runner.make_test_probability(name)

    best_params = pd.DataFrame(best_param_rows)
    selected_by_cv = runner.selected_model_by_cv()
    best_params.loc[best_params["model"] == selected_by_cv, "selected_by_cv_pr_auc"] = True
    best_params.to_csv(TABLE_DIR / "best_params.csv", index=False, encoding="utf-8-sig")

    # Majority-class baseline for context.
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(runner.X_train, runner.y_train)
    dummy_proba = dummy.predict_proba(runner.X_test)[:, 1]
    dummy_pred = dummy.predict(runner.X_test)
    dummy_metrics = compute_binary_metrics(runner.y_test.to_numpy(), dummy_proba, DEFAULT_THRESHOLD)
    dummy_metrics.update(
        {
            "model": "dummy_majority",
            "cv_pr_auc_mean": np.nan,
            "cv_pr_auc_std": np.nan,
            "cv_pr_auc_train": np.nan,
            "prediction_all_zero": bool(np.all(dummy_pred == 0)),
            "test_positive_rate": float(runner.y_test.mean()),
        }
    )

    model_rows: list[dict[str, object]] = []
    for name, config in models.items():
        row = runner.evaluate_test(name)
        row["label"] = config["label"]
        model_rows.append(row)
    model_rows.append(dummy_metrics)
    model_comparison = pd.DataFrame(model_rows)
    model_comparison["selected_by_cv_pr_auc"] = model_comparison["model"] == selected_by_cv
    model_comparison.to_csv(TABLE_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    # Threshold analysis on OOF predictions only.
    threshold_tables: dict[str, pd.DataFrame] = {}
    threshold_best_rows: list[dict[str, object]] = []
    threshold_adjusted_rows: list[dict[str, object]] = []
    for name, config in models.items():
        table, best_row = runner.threshold_analysis(name)
        threshold_tables[name] = table
        threshold_best_rows.append(best_row)
        test_metrics = compute_binary_metrics(
            runner.y_test.to_numpy(), runner.test_probability[name], float(best_row["threshold"])
        )
        test_metrics.update({"model": name, "label": config["label"], "selection_data": "OOF F1 maximum"})
        threshold_adjusted_rows.append(test_metrics)
    pd.concat(threshold_tables.values(), ignore_index=True).to_csv(
        TABLE_DIR / "threshold_analysis.csv", index=False, encoding="utf-8-sig"
    )
    threshold_best = pd.DataFrame(threshold_best_rows).sort_values("model").reset_index(drop=True)
    threshold_best.to_csv(TABLE_DIR / "threshold_best.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(threshold_adjusted_rows).to_csv(
        TABLE_DIR / "threshold_adjusted_test_metrics.csv", index=False, encoding="utf-8-sig"
    )

    # Classification reports and confusion matrices at the default threshold.
    for name in ["lr_raw", "lr_log1p", "rf"]:
        runner.calibration_report(name).to_csv(
            TABLE_DIR / f"classification_report_{name}.csv", index=False, encoding="utf-8-sig"
        )
        runner.confusion_table(name).to_csv(
            TABLE_DIR / f"confusion_matrix_{name}.csv", encoding="utf-8-sig"
        )

    # Select the best LR variant by CV PR-AUC for coefficient reporting.
    lr_names = ["lr_raw", "lr_log1p"]
    best_lr_name = max(lr_names, key=lambda name: runner.fitted[name].best_score_)

    # Extract LR coefficients.
    lr_grid = runner.fitted[best_lr_name]
    prep = lr_grid.best_estimator_.named_steps["prep"]
    feature_names_raw = prep.get_feature_names_out()
    feature_names_display = clean_feature_names(feature_names_raw)
    coefficients = lr_grid.best_estimator_.named_steps["model"].coef_.ravel()
    lr_coef = pd.DataFrame(
        {
            "transformed_feature": [str(name) for name in feature_names_raw],
            "display_feature": feature_names_display,
            "coefficient_log_odds": coefficients.astype(float),
            "odds_ratio": np.exp(coefficients).astype(float),
        }
    ).sort_values("coefficient_log_odds", key=lambda series: series.abs(), ascending=False)
    lr_coef.to_csv(TABLE_DIR / "lr_coefficients.csv", index=False, encoding="utf-8-sig")

    # RF permutation importance on test set; no feature selection follows from it.
    rf_grid = runner.fitted["rf"]
    permutation = permutation_importance(
        rf_grid.best_estimator_,
        runner.X_test,
        runner.y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    rf_importance = (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    rf_importance.to_csv(TABLE_DIR / "rf_permutation_importance.csv", index=False, encoding="utf-8-sig")

    # Error analysis for the model selected by CV PR-AUC.
    selected_name = selected_by_cv
    error_summary_by(runner, selected_name, "Month").to_csv(
        TABLE_DIR / "error_by_month_selected_model.csv", index=False, encoding="utf-8-sig"
    )
    error_summary_by(runner, selected_name, "VisitorType").to_csv(
        TABLE_DIR / "error_by_visitor_type_selected_model.csv", index=False, encoding="utf-8-sig"
    )

    # Test predictions for reproducibility and later inspection.
    for name in ["lr_raw", "lr_log1p", "rf"]:
        pd.DataFrame(
            {
                "model": name,
                "y_true": runner.y_test.to_numpy(),
                "probability_positive": runner.test_probability[name],
                "prediction_0_5": runner.test_predictions[name],
            }
        ).to_csv(TABLE_DIR / f"test_predictions_{name}.csv", index=False, encoding="utf-8-sig")

    # Figures.
    labels_for_plots = {
        best_lr_name: "逻辑回归（log1p）" if best_lr_name == "lr_log1p" else "逻辑回归（原始特征）",
        "rf": "随机森林（简单模型）",
    }
    plot_roc_pr_curves(runner, labels_for_plots)
    plot_confusion_matrices(runner, labels_for_plots)
    plot_rf_permutation_importance(rf_importance)
    plot_lr_coefficients(lr_coef, str(labels_for_plots[best_lr_name]))
    plot_threshold_curves(threshold_tables, {"lr_raw": "逻辑回归（原始特征）", "rf": "随机森林（简单模型）"})

    write_metadata(runner, best_params, selected_by_cv, rf_selection)

    print("=== 建模与测试评估完成 ===")
    print("训练集/测试集：")
    print(split_summary.to_string(index=False))
    print("\n最佳参数与 CV PR-AUC：")
    print(best_params.to_string(index=False))
    print("\n测试集性能（阈值=0.5）：")
    print(
        model_comparison[
            ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]
        ].to_string(index=False)
    )
    print("\nCV PR-AUC 最优模型：", selected_by_cv)
    print("最佳逻辑回归预处理版本：", best_lr_name)
    print(
        "随机森林简单模型优先选择：",
        json.dumps(rf_selection["selected_params"], ensure_ascii=False, sort_keys=True),
        f"（CV PR-AUC={rf_selection['selected_cv_pr_auc']:.4f}，训练内部={rf_selection['selected_train_pr_auc']:.4f}）",
    )
    print("\n测试集 0.5 阈值调整后的指标：")
    print(pd.DataFrame(threshold_adjusted_rows)[["model", "threshold", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]].to_string(index=False))
    print("\n随机森林前 10 个置换重要性特征：")
    print(rf_importance.head(10).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except ModelingError as exc:
        print(f"建模流程中止：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
