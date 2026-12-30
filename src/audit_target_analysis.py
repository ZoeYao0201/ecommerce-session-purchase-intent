"""Data audit and target-variable analysis for the online shoppers dataset.

Run from anywhere:
    python src/audit_target_analysis.py

The raw sample is audited as downloaded. Target-variable inference uses the
deduplicated sample as the primary analytic sample because the report and the
later modelling stage use that sample; raw-vs-deduplicated target rates are also
reported for transparency.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_shoppers_intention.csv"
DEDUP_PATH = PROJECT_ROOT / "data" / "processed" / "online_shoppers_intention_dedup.csv"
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
REQUIRED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET]
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_ORDER = ["New_Visitor", "Other", "Returning_Visitor"]
WEEKEND_LABELS = {"False": "非周末", "True": "周末"}
VISITOR_LABELS = {
    "New_Visitor": "新访客",
    "Returning_Visitor": "回访访客",
    "Other": "其他",
}
MIN_GROUP_SIZE = 50
ALPHA = 0.05

COLORS = {
    "ink": "#264653",
    "positive": "#2A9D8F",
    "negative": "#8D99AE",
    "accent": "#E9C46A",
    "warm": "#E76F51",
    "grid": "#D9E2EC",
    "light": "#F7F9FC",
}


class DataAuditError(ValueError):
    """Raised when the input data cannot be audited safely."""


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def benjamini_hochberg(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty(n, dtype=float)
    q[order] = q_sorted
    return q


def cramers_v(table: np.ndarray, chi2: float) -> float:
    """Cramer's V effect size for a contingency table."""
    n = table.sum()
    min_dimension = min(table.shape) - 1
    if n == 0 or min_dimension <= 0:
        return np.nan
    return float(np.sqrt(chi2 / (n * min_dimension)))


def level_to_string(value: object) -> str:
    """Stable string representation for boolean/integer/string category levels."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


class DatasetAuditor:
    """Load and audit the raw session-level dataset."""

    def __init__(self, csv_path: Path, target: str = TARGET) -> None:
        self.csv_path = Path(csv_path)
        self.target = target

    def load(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise DataAuditError(f"找不到数据文件：{self.csv_path}")
        try:
            df = pd.read_csv(self.csv_path)
        except Exception as exc:  # noqa: BLE001 - re-raise with domain context
            raise DataAuditError(f"读取 CSV 失败：{self.csv_path}") from exc
        if df.empty:
            raise DataAuditError("CSV 为空，无法进行数据审计")
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
        if missing_columns:
            raise DataAuditError(f"缺少必要字段：{missing_columns}")
        if self.target not in df.columns:
            raise DataAuditError(f"缺少目标字段：{self.target}")
        if not pd.api.types.is_bool_dtype(df[self.target]):
            raise DataAuditError(f"目标字段 {self.target} 必须为布尔类型")
        if df[self.target].isna().any():
            raise DataAuditError(f"目标字段 {self.target} 存在缺失值")
        return df

    def duplicates_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        feature_columns = [column for column in REQUIRED_COLUMNS if column != self.target]
        extra_duplicate_rows = int(df.duplicated().sum())
        duplicate_mask = df.duplicated(keep=False)
        group_keys = feature_columns + [self.target]
        duplicate_group_count = int(df.loc[duplicate_mask].groupby(group_keys, dropna=False).ngroups)
        duplicate_rows_in_groups = int(duplicate_mask.sum())
        conflict_groups = int(
            (df.groupby(feature_columns, dropna=False)[self.target].nunique() > 1).sum()
        )
        target_breakdown = (
            df.loc[df.duplicated(), self.target]
            .map({True: "True", False: "False"})
            .value_counts()
            .to_dict()
        )
        metrics = [
            ("exact_extra_duplicate_rows", extra_duplicate_rows, "按 18 列完全一致计算的额外重复行"),
            ("duplicate_groups", duplicate_group_count, "完全重复记录所在的不同特征组合组数"),
            ("rows_in_duplicate_groups", duplicate_rows_in_groups, "所有重复组内的记录数（包括每组保留的首条）"),
            ("feature_label_conflict_groups", conflict_groups, "特征完全相同但目标不同的组数"),
            ("duplicate_true_target", int(target_breakdown.get("True", 0)), "被判定为额外重复的正类行数"),
            ("duplicate_false_target", int(target_breakdown.get("False", 0)), "被判定为额外重复的负类行数"),
        ]
        return pd.DataFrame(metrics, columns=["metric", "value", "note"])

    def audit_checks(self, df: pd.DataFrame, dedup: pd.DataFrame) -> pd.DataFrame:
        checks: list[dict[str, object]] = []
        missing_total = int(df.isna().sum().sum())
        numeric_values = df[NUMERIC_FEATURES]
        negative_cells = int((numeric_values < 0).sum().sum())
        infinite_cells = int(np.isinf(numeric_values.to_numpy()).sum())
        rates_out_of_range = int(
            ((df[["BounceRates", "ExitRates", "SpecialDay"]] < 0)
             | (df[["BounceRates", "ExitRates", "SpecialDay"]] > 1)).sum().sum()
        )
        zero_pages = int((df[["Administrative", "Informational", "ProductRelated"]] == 0).all(axis=1).sum())
        duration_positive_zero_pages = 0
        pages_positive_zero_duration = 0
        for pages, duration in [
            ("Administrative", "Administrative_Duration"),
            ("Informational", "Informational_Duration"),
            ("ProductRelated", "ProductRelated_Duration"),
        ]:
            duration_positive_zero_pages += int(((df[pages] == 0) & (df[duration] > 0)).sum())
            pages_positive_zero_duration += int(((df[pages] > 0) & (df[duration] == 0)).sum())
        duplicates = int(df.duplicated().sum())
        conflict_groups = int(
            (df.groupby([c for c in REQUIRED_COLUMNS if c != self.target], dropna=False)[self.target].nunique() > 1).sum()
        )
        rare_levels = 0
        for feature in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
            rare_levels += int((df[feature].value_counts() < MIN_GROUP_SIZE).sum())
        checks.extend(
            [
                {"check": "数据形状", "value": f"{df.shape[0]:,} 行 × {df.shape[1]} 列", "status": "PASS", "note": "原始文件实际读取结果"},
                {"check": "必要字段", "value": f"{len([c for c in REQUIRED_COLUMNS if c in df.columns])}/{len(REQUIRED_COLUMNS)}", "status": "PASS", "note": "17 个特征 + 目标 Revenue 均存在"},
                {"check": "缺失值", "value": f"{missing_total:,}", "status": "PASS" if missing_total == 0 else "WARN", "note": "逐列统计所有列的 NA/NaN"},
                {"check": "目标变量类型与取值", "value": "bool；False / True", "status": "PASS", "note": "Revenue 为二分类布尔标签，不是金额"},
                {"check": "数值列负数单元格", "value": f"{negative_cells:,}", "status": "PASS" if negative_cells == 0 else "WARN", "note": "10 个数值特征均为非负"},
                {"check": "数值列无穷值", "value": f"{infinite_cells:,}", "status": "PASS" if infinite_cells == 0 else "WARN", "note": "检查 +inf/-inf"},
                {"check": "比例/接近度范围", "value": f"{rates_out_of_range:,} 个越界单元格", "status": "PASS" if rates_out_of_range == 0 else "WARN", "note": "BounceRates、ExitRates、SpecialDay 均落在 [0,1]"},
                {"check": "完全重复行", "value": f"{duplicates:,} 条额外重复", "status": "WARN" if duplicates else "PASS", "note": "全部列相同且目标相同的额外重复行；已另存去重版"},
                {"check": "相同特征、不同目标", "value": f"{conflict_groups:,} 组", "status": "PASS" if conflict_groups == 0 else "WARN", "note": "按 17 个特征分组检查目标是否唯一"},
                {"check": "去重后样本", "value": f"{len(dedup):,} 行", "status": "INFO", "note": f"去重减少 {len(df) - len(dedup):,} 行；去重版作为目标分析主样本"},
                {"check": "有停留时间但页面数为 0", "value": f"{duration_positive_zero_pages:,} 行", "status": "PASS" if duration_positive_zero_pages == 0 else "WARN", "note": "检查三个页面类别的时间和页面数是否矛盾"},
                {"check": "有页面但停留时间为 0", "value": f"{pages_positive_zero_duration:,} 行", "status": "INFO", "note": "可能是真实零停留或分析记录方式，不直接作为错误删除"},
                {"check": "三类页面计数全为 0", "value": f"{zero_pages:,} 行", "status": "INFO", "note": "仍需保留，除非另有证据证明是无效记录"},
                {"check": "类别特征稀有编码水平", "value": f"{rare_levels} 个水平（n<{MIN_GROUP_SIZE}）", "status": "INFO", "note": "OperatingSystems / Browser / Region / TrafficType；卡方检验中合并为 Other_rare"},
            ]
        )
        return pd.DataFrame(checks)

    def numeric_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature in NUMERIC_FEATURES:
            series = df[feature].astype(float)
            q1, median, q3 = series.quantile([0.25, 0.5, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outliers = int(((series < lower) | (series > upper)).sum())
            rows.append(
                {
                    "feature": feature,
                    "count": int(series.count()),
                    "missing_count": int(series.isna().sum()),
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "p01": float(series.quantile(0.01)),
                    "p25": float(q1),
                    "median": float(median),
                    "p75": float(q3),
                    "p95": float(series.quantile(0.95)),
                    "p99": float(series.quantile(0.99)),
                    "max": float(series.max()),
                    "zero_count": int((series == 0).sum()),
                    "zero_rate": float((series == 0).mean()),
                    "skewness": float(series.skew()),
                    "iqr_outlier_count": outliers,
                    "iqr_outlier_rate": float(outliers / len(series)),
                }
            )
        return pd.DataFrame(rows)

    def categorical_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature in CATEGORICAL_FEATURES:
            counts = df[feature].value_counts(dropna=False)
            for order, (level, count) in enumerate(counts.items(), start=1):
                rows.append(
                    {
                        "feature": feature,
                        "level": level_to_string(level),
                        "level_rank_by_count": order,
                        "count": int(count),
                        "share": float(count / len(df)),
                        "is_rare_n_lt_50": bool(count < MIN_GROUP_SIZE),
                    }
                )
        return pd.DataFrame(rows)


class TargetAnalyzer:
    """Target-variable statistics on a session-level sample."""

    def __init__(self, df: pd.DataFrame, target: str = TARGET, min_group_size: int = MIN_GROUP_SIZE) -> None:
        if target not in df.columns:
            raise DataAuditError(f"缺少目标字段：{target}")
        if not pd.api.types.is_bool_dtype(df[target]):
            raise DataAuditError(f"目标字段 {target} 必须为布尔类型")
        if df[target].isna().any():
            raise DataAuditError(f"目标字段 {target} 存在缺失值")
        self.df = df.copy()
        self.target = target
        self.y = df[target].astype(int)
        self.min_group_size = min_group_size

    def distribution(self, sample: str) -> dict[str, object]:
        n = len(self.df)
        positive = int(self.y.sum())
        negative = n - positive
        ci_low, ci_high = wilson_ci(positive, n)
        return {
            "sample": sample,
            "n": n,
            "positive": positive,
            "negative": negative,
            "positive_rate": positive / n,
            "negative_rate": negative / n,
            "ci_low_wilson_95": ci_low,
            "ci_high_wilson_95": ci_high,
            "negative_to_positive_ratio": negative / positive,
            "majority_class_accuracy": max(positive, negative) / n,
        }

    def numeric_associations(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature in NUMERIC_FEATURES:
            values = self.df[feature].astype(float)
            positive_values = values[self.y == 1]
            negative_values = values[self.y == 0]
            u_stat, p_value = stats.mannwhitneyu(
                positive_values, negative_values, alternative="two-sided"
            )
            n_pos, n_neg = len(positive_values), len(negative_values)
            rank_biserial = 2.0 * u_stat / (n_pos * n_neg) - 1.0
            rho, _ = stats.spearmanr(values, self.y)
            rows.append(
                {
                    "feature": feature,
                    "n_positive": n_pos,
                    "n_negative": n_neg,
                    "mean_positive": float(positive_values.mean()),
                    "mean_negative": float(negative_values.mean()),
                    "median_positive": float(positive_values.median()),
                    "median_negative": float(negative_values.median()),
                    "std_positive": float(positive_values.std()),
                    "std_negative": float(negative_values.std()),
                    "zero_rate_positive": float((positive_values == 0).mean()),
                    "zero_rate_negative": float((negative_values == 0).mean()),
                    "mannwhitney_u": float(u_stat),
                    "p_value": float(p_value),
                    "rank_biserial": float(rank_biserial),
                    "spearman_rho": float(rho),
                }
            )
        return pd.DataFrame(rows)

    def category_rates(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature in CATEGORICAL_FEATURES:
            counts = self.df[feature].value_counts(dropna=False)
            for level in counts.index:
                mask = self.df[feature] == level
                group = self.df.loc[mask]
                n = len(group)
                k = int(group[self.target].sum())
                low, high = wilson_ci(k, n)
                rows.append(
                    {
                        "feature": feature,
                        "level": level_to_string(level),
                        "n": n,
                        "positive": k,
                        "negative": n - k,
                        "positive_rate": k / n,
                        "ci_low_wilson_95": low,
                        "ci_high_wilson_95": high,
                        "share_within_feature": n / len(self.df),
                    }
                )
        return pd.DataFrame(rows)

    def categorical_associations(self) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for feature in CATEGORICAL_FEATURES:
            series = self.df[feature].copy()
            counts = series.value_counts()
            rare_levels = sorted(counts[counts < self.min_group_size].index.tolist(), key=str)
            if rare_levels:
                series = series.where(~series.isin(rare_levels), "Other_rare")
            table = pd.crosstab(series, self.y).reindex(columns=[0, 1], fill_value=0)
            chi2, p_value, dof, expected = stats.chi2_contingency(table.to_numpy(), correction=False)
            min_expected = float(expected.min())
            expected_lt5 = int((expected < 5).sum())
            rows.append(
                {
                    "feature": feature,
                    "original_levels": int(self.df[feature].nunique()),
                    "analyzed_levels": int(table.shape[0]),
                    "min_group_size_rule": self.min_group_size,
                    "rare_levels_merged": "|".join(str(level) for level in rare_levels),
                    "chi2": float(chi2),
                    "dof": int(dof),
                    "p_value": float(p_value),
                    "cramers_v": cramers_v(table.to_numpy(), float(chi2)),
                    "min_expected_count": min_expected,
                    "cells_expected_lt5": expected_lt5,
                    "note": (
                        "稀有水平已合并；" if rare_levels else ""
                    ) + ("存在期望频数<5的单元格，卡方近似需谨慎" if expected_lt5 else "期望频数满足常用近似要求"),
                }
            )
        return pd.DataFrame(rows)

    def zero_flag_summary(self) -> pd.DataFrame:
        flags = {
            "PageValues > 0": self.df["PageValues"] > 0,
            "SpecialDay > 0": self.df["SpecialDay"] > 0,
            "Administrative > 0": self.df["Administrative"] > 0,
            "Informational > 0": self.df["Informational"] > 0,
            "ProductRelated > 0": self.df["ProductRelated"] > 0,
        }
        rows: list[dict[str, object]] = []
        for name, flag in flags.items():
            table = pd.crosstab(flag, self.y).reindex(index=[False, True], columns=[0, 1], fill_value=0)
            a, b = int(table.loc[True, 1]), int(table.loc[True, 0])
            c, d = int(table.loc[False, 1]), int(table.loc[False, 0])
            n_true, n_false = a + b, c + d
            rate_true, rate_false = a / n_true, c / n_false
            ci_true = wilson_ci(a, n_true)
            ci_false = wilson_ci(c, n_false)
            odds_ratio = (a * d) / (b * c) if b * c > 0 else np.nan
            chi2, p_value, _, _ = stats.chi2_contingency(table.to_numpy(), correction=False)
            rows.append(
                {
                    "flag": name,
                    "n_true": n_true,
                    "positive_true": a,
                    "positive_rate_true": rate_true,
                    "ci_low_true": ci_true[0],
                    "ci_high_true": ci_true[1],
                    "n_false": n_false,
                    "positive_false": c,
                    "positive_rate_false": rate_false,
                    "ci_low_false": ci_false[0],
                    "ci_high_false": ci_false[1],
                    "rate_difference_pp": (rate_true - rate_false) * 100,
                    "odds_ratio_true_vs_false": float(odds_ratio),
                    "chi2_p_value": float(p_value),
                }
            )
        result = pd.DataFrame(rows)
        result["q_value_bh"] = benjamini_hochberg(result["chi2_p_value"].to_numpy())
        return result


def add_fdr_adjustment(numeric: pd.DataFrame, categorical: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach BH q-values across all numeric and categorical association tests."""
    numeric = numeric.copy()
    categorical = categorical.copy()
    q_values = benjamini_hochberg(
        np.concatenate([numeric["p_value"].to_numpy(), categorical["p_value"].to_numpy()])
    )
    numeric["q_value_bh"] = q_values[: len(numeric)]
    categorical["q_value_bh"] = q_values[len(numeric) :]
    return numeric, categorical


def combined_test_table(numeric: pd.DataFrame, categorical: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for record in numeric.to_dict("records"):
        rows.append(
            {
                "test_family": "numeric",
                "feature": record["feature"],
                "test": "Mann-Whitney U（双侧）",
                "statistic": record["mannwhitney_u"],
                "p_value": record["p_value"],
                "q_value_bh": record["q_value_bh"],
                "effect_size_name": "rank_biserial",
                "effect_size": record["rank_biserial"],
                "note": "正类 vs 负类；效应量>0 表示正类倾向更大",
            }
        )
    for record in categorical.to_dict("records"):
        rows.append(
            {
                "test_family": "categorical",
                "feature": record["feature"],
                "test": "Pearson 卡方（无 Yates 校正）",
                "statistic": record["chi2"],
                "p_value": record["p_value"],
                "q_value_bh": record["q_value_bh"],
                "effect_size_name": "cramers_v",
                "effect_size": record["cramers_v"],
                "note": record["note"],
            }
        )
    return pd.DataFrame(rows)


def setup_plotting() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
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


def plot_target_distribution(target_df: pd.DataFrame) -> None:
    row = target_df.loc[target_df["sample"] == "dedup_primary"].iloc[0]
    counts = [row["negative"], row["positive"]]
    labels = ["未购买\nRevenue=False", "购买\nRevenue=True"]
    colors = [COLORS["negative"], COLORS["positive"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    bars = ax.bar(labels, counts, color=colors, width=0.55)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.015,
            f"{count:,}\n({count / sum(counts):.2%})",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=COLORS["ink"],
        )
    ax.set_ylim(0, max(counts) * 1.23)
    ax.set_ylabel("会话数")
    ax.set_title("目标变量 Revenue 的类别分布（去重版，n=12,205）")
    ax.text(
        0.99,
        0.97,
        f"正类占比 = {row['positive_rate']:.2%}\nWilson 95% CI = [{row['ci_low_wilson_95']:.2%}, {row['ci_high_wilson_95']:.2%}]",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color=COLORS["ink"],
        bbox=dict(boxstyle="round,pad=0.45", facecolor=COLORS["light"], edgecolor=COLORS["grid"]),
    )
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    save_figure(fig, "fig1_target_distribution.png")


def plot_numeric_associations(numeric: pd.DataFrame) -> None:
    data = numeric.sort_values("spearman_rho")
    colors = [COLORS["positive"] if value >= 0 else COLORS["warm"] for value in data["spearman_rho"]]
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    bars = ax.barh(data["feature"], data["spearman_rho"], color=colors, height=0.62)
    for bar, value in zip(bars, data["spearman_rho"]):
        offset = 0.012 if value >= 0 else -0.012
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=9.5,
            color=COLORS["ink"],
        )
    ax.axvline(0, color=COLORS["ink"], linewidth=1)
    ax.set_xlim(min(-0.08, data["spearman_rho"].min() - 0.10), data["spearman_rho"].max() + 0.10)
    ax.set_xlabel("Spearman 相关系数 ρ（与 Revenue=1 的关联）")
    ax.set_title("数值特征与购买标签的 Spearman 相关（去重版）")
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    save_figure(fig, "fig2_numeric_target_associations.png")


def annotate_rate(ax: plt.Axes, x: float, rate: float, ci_low: float, ci_high: float, n: int) -> None:
    ax.errorbar(
        x,
        rate * 100,
        yerr=[[(rate - ci_low) * 100], [(ci_high - rate) * 100]],
        fmt="none",
        ecolor=COLORS["ink"],
        elinewidth=1.2,
        capsize=4,
        capthick=1.2,
    )
    ax.text(x, ci_high * 100 + 1.0, f"{rate:.1%}\n(n={n:,})", ha="center", va="bottom", fontsize=8.5)


def plot_month_conversion(category_rates: pd.DataFrame) -> None:
    data = category_rates.loc[category_rates["feature"] == "Month"].set_index("level")
    data = data.reindex(MONTH_ORDER).dropna(subset=["n"])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.08, 1]})
    ax1, ax2 = axes
    ax1.bar(data.index, data["n"], color=COLORS["negative"], width=0.62)
    for i, value in enumerate(data["n"]):
        ax1.text(i, value + max(data["n"]) * 0.015, f"{int(value):,}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_title("各月份会话量")
    ax1.set_ylabel("会话数")
    ax1.set_xlabel("月份")
    ax1.tick_params(axis="x", rotation=45)
    ax1.set_ylim(0, max(data["n"]) * 1.16)
    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax1.set_axisbelow(True)

    positions = np.arange(len(data))
    rates = data["positive_rate"].to_numpy() * 100
    ax2.bar(positions, rates, color=COLORS["positive"], width=0.62)
    for i, (_, row) in enumerate(data.iterrows()):
        ax2.errorbar(
            i,
            row["positive_rate"] * 100,
            yerr=[[(row["positive_rate"] - row["ci_low_wilson_95"]) * 100],
                  [(row["ci_high_wilson_95"] - row["positive_rate"]) * 100]],
            fmt="none",
            ecolor=COLORS["ink"],
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        ax2.text(i, row["ci_high_wilson_95"] * 100 + 0.9, f"{row['positive_rate']:.1%}", ha="center", va="bottom", fontsize=8.2)
    ax2.set_xticks(positions, data.index, rotation=45)
    ax2.set_ylim(0, max(data["ci_high_wilson_95"]) * 100 + 6)
    ax2.set_title("各月份购买率（含 Wilson 95% CI）")
    ax2.set_ylabel("购买率 (%)")
    ax2.set_xlabel("月份")
    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax2.set_axisbelow(True)
    fig.suptitle("月份与购买率：会话量与 Wilson 95% 置信区间", fontsize=13.5, y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig3_conversion_by_month.png")


def plot_visitor_weekend(category_rates: pd.DataFrame) -> None:
    visitor = category_rates.loc[category_rates["feature"] == "VisitorType"].set_index("level").reindex(VISITOR_ORDER).dropna(subset=["n"])
    weekend = category_rates.loc[category_rates["feature"] == "Weekend"].set_index("level").reindex(["False", "True"]).dropna(subset=["n"])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax1, ax2 = axes
    x1 = np.arange(len(visitor))
    ax1.bar(x1, visitor["positive_rate"] * 100, color=[COLORS["positive"], COLORS["accent"], COLORS["negative"]][: len(visitor)], width=0.58)
    for i, (_, row) in enumerate(visitor.iterrows()):
        ax1.errorbar(
            i,
            row["positive_rate"] * 100,
            yerr=[[(row["positive_rate"] - row["ci_low_wilson_95"]) * 100],
                  [(row["ci_high_wilson_95"] - row["positive_rate"]) * 100]],
            fmt="none",
            ecolor=COLORS["ink"],
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        ax1.text(i, row["ci_high_wilson_95"] * 100 + 0.9, f"{row['positive_rate']:.1%}\n(n={int(row['n']):,})", ha="center", va="bottom", fontsize=8.8)
    ax1.set_xticks(x1, [VISITOR_LABELS.get(level, level) for level in visitor.index])
    ax1.set_ylim(0, max(visitor["ci_high_wilson_95"]) * 100 + 6)
    ax1.set_title("不同访客类型的购买率")
    ax1.set_ylabel("购买率 (%)")
    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax1.set_axisbelow(True)

    x2 = np.arange(len(weekend))
    ax2.bar(x2, weekend["positive_rate"] * 100, color=[COLORS["negative"], COLORS["positive"]][: len(weekend)], width=0.55)
    for i, (_, row) in enumerate(weekend.iterrows()):
        ax2.errorbar(
            i,
            row["positive_rate"] * 100,
            yerr=[[(row["positive_rate"] - row["ci_low_wilson_95"]) * 100],
                  [(row["ci_high_wilson_95"] - row["positive_rate"]) * 100]],
            fmt="none",
            ecolor=COLORS["ink"],
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        ax2.text(i, row["ci_high_wilson_95"] * 100 + 0.9, f"{row['positive_rate']:.1%}\n(n={int(row['n']):,})", ha="center", va="bottom", fontsize=8.8)
    ax2.set_xticks(x2, [WEEKEND_LABELS.get(level, level) for level in weekend.index])
    ax2.set_ylim(0, max(weekend["ci_high_wilson_95"]) * 100 + 6)
    ax2.set_title("周末与非周末购买率")
    ax2.set_ylabel("购买率 (%)")
    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax2.set_axisbelow(True)
    fig.suptitle("访客类型和周末的购买率差异（带 Wilson 95% CI）", fontsize=13.5, y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig4_visitor_weekend_conversion.png")


def plot_numeric_correlation_heatmap(df: pd.DataFrame) -> None:
    corr_df = df[NUMERIC_FEATURES].copy()
    corr_df["Revenue (0/1)"] = self_target_int(df)
    corr = corr_df.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.4, 7.8))
    image = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    labels = list(corr.columns)
    ax.set_xticks(np.arange(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.1,
                color="white" if abs(value) > 0.55 else COLORS["ink"],
            )
    fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03, label="Spearman 相关系数")
    ax.set_title("数值特征之间的 Spearman 相关矩阵（去重版）", pad=14)
    fig.tight_layout()
    save_figure(fig, "fig5_numeric_correlation_heatmap.png")


def self_target_int(df: pd.DataFrame) -> pd.Series:
    """Helper kept outside a class so the heat-map function stays simple."""
    return df[TARGET].astype(int)


def plot_pagevalues_flag(flags: pd.DataFrame) -> None:
    row = flags.loc[flags["flag"] == "PageValues > 0"].iloc[0]
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    labels = ["PageValues = 0", "PageValues > 0"]
    rates = [row["positive_rate_false"] * 100, row["positive_rate_true"] * 100]
    ns = [row["n_false"], row["n_true"]]
    cis = [(row["ci_low_false"] * 100, row["ci_high_false"] * 100),
           (row["ci_low_true"] * 100, row["ci_high_true"] * 100)]
    bars = ax.bar(labels, rates, color=[COLORS["negative"], COLORS["positive"]], width=0.55)
    for i, (bar, rate, n, ci) in enumerate(zip(bars, rates, ns, cis)):
        ax.errorbar(
            i,
            rate,
            yerr=[[rate - ci[0]], [ci[1] - rate]],
            fmt="none",
            ecolor=COLORS["ink"],
            elinewidth=1.2,
            capsize=4,
            capthick=1.2,
        )
        ax.text(i, ci[1] + 1.5, f"{rate:.1f}%\n(n={int(n):,})", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(0, max(ci[1] for ci in cis) + 11)
    ax.set_ylabel("购买率 (%)")
    ax.set_title("PageValues 是否大于 0 与购买率")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    save_figure(fig, "fig6_pagevalues_flag_conversion.png")


def write_metadata(target_df: pd.DataFrame, checks: pd.DataFrame, numeric: pd.DataFrame, categorical: pd.DataFrame) -> None:
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "primary_target_sample": "deduplicated (n=12,205)",
        "audit_sample": "raw (n=12,330)",
        "deduplication_rule": "drop exact duplicate rows across all 18 columns; do not modify values otherwise",
        "target": TARGET,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "chi_square_rare_level_rule": f"levels with n<{MIN_GROUP_SIZE} merged into Other_rare for categorical association tests",
        "multiple_testing": "Benjamini-Hochberg FDR across 10 numeric Mann-Whitney tests and 7 categorical chi-square tests",
        "alpha": ALPHA,
        "input_files": {
            "raw": {"path": str(RAW_PATH), "sha256": sha256(RAW_PATH)},
            "dedup": {"path": str(DEDUP_PATH), "sha256": sha256(DEDUP_PATH)},
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "outputs": {
            "tables": sorted(path.name for path in TABLE_DIR.glob("*.csv")),
            "figures": sorted(path.name for path in FIGURE_DIR.glob("*.png")),
        },
        "sample_counts": {
            "raw_n": int(len(pd.read_csv(RAW_PATH))),
            "dedup_n": int(pd.read_csv(DEDUP_PATH).shape[0]),
            "target_positive_dedup": int(target_df.loc[target_df["sample"] == "dedup_primary", "positive"].iloc[0]),
        },
    }
    (PROJECT_ROOT / "outputs" / "analysis_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    setup_plotting()
    auditor = DatasetAuditor(RAW_PATH)
    raw = auditor.load()
    if not DEDUP_PATH.exists():
        raise DataAuditError(f"找不到去重版数据：{DEDUP_PATH}")
    dedup = pd.read_csv(DEDUP_PATH)
    expected_dedup = raw.drop_duplicates().reset_index(drop=True)
    if not dedup.equals(expected_dedup):
        raise DataAuditError("去重版数据与原始数据执行 drop_duplicates 后的结果不一致")

    duplicate_table = auditor.duplicates_summary(raw)
    checks = auditor.audit_checks(raw, dedup)
    numeric_profile = auditor.numeric_profile(raw)
    categorical_profile = auditor.categorical_profile(raw)

    raw_target = TargetAnalyzer(raw).distribution("raw")
    dedup_target = TargetAnalyzer(dedup).distribution("dedup_primary")
    target_df = pd.DataFrame([raw_target, dedup_target])

    analyzer = TargetAnalyzer(dedup)
    numeric_assoc = analyzer.numeric_associations()
    category_rates = analyzer.category_rates()
    categorical_assoc = analyzer.categorical_associations()
    numeric_assoc, categorical_assoc = add_fdr_adjustment(numeric_assoc, categorical_assoc)
    all_tests = combined_test_table(numeric_assoc, categorical_assoc)
    flags = analyzer.zero_flag_summary()

    numeric_assoc_sorted = numeric_assoc.sort_values("rank_biserial", key=lambda s: s.abs(), ascending=False)
    category_tests_sorted = categorical_assoc.sort_values("cramers_v", ascending=False)

    tables = {
        "audit_duplicates.csv": duplicate_table,
        "audit_checks.csv": checks,
        "numeric_profile.csv": numeric_profile,
        "categorical_profile.csv": categorical_profile,
        "target_distribution.csv": target_df,
        "target_numeric_associations.csv": numeric_assoc_sorted,
        "target_category_rates.csv": category_rates,
        "target_categorical_associations.csv": category_tests_sorted,
        "target_zero_flag_summary.csv": flags,
        "target_all_association_tests.csv": all_tests,
    }
    for filename, frame in tables.items():
        frame.to_csv(TABLE_DIR / filename, index=False, encoding="utf-8-sig")

    plot_target_distribution(target_df)
    plot_numeric_associations(numeric_assoc)
    plot_month_conversion(category_rates)
    plot_visitor_weekend(category_rates)
    plot_numeric_correlation_heatmap(dedup)
    plot_pagevalues_flag(flags)
    write_metadata(target_df, checks, numeric_assoc, categorical_assoc)

    print("=== 数据审计与目标变量分析完成 ===")
    print(f"原始数据: {len(raw):,} 行 × {raw.shape[1]} 列；缺失 {int(raw.isna().sum().sum()):,}；完全重复额外行 {int(raw.duplicated().sum()):,}")
    print(f"目标分析主样本（去重版）: {len(dedup):,} 行；正类 {int(dedup[TARGET].sum()):,}；正类率 {dedup[TARGET].mean():.4%}")
    print("输出表格:", TABLE_DIR)
    print("输出图表:", FIGURE_DIR)
    print("关键关联（按 |rank_biserial| 排序前 5）:")
    print(numeric_assoc_sorted[["feature", "rank_biserial", "spearman_rho", "p_value", "q_value_bh"]].head().to_string(index=False))
    print("类别关联（按 Cramér's V 排序）:")
    print(category_tests_sorted[["feature", "cramers_v", "p_value", "q_value_bh", "cells_expected_lt5"]].to_string(index=False))


if __name__ == "__main__":
    main()
