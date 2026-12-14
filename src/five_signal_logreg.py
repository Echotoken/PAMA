#!/usr/bin/env python3
"""Leakage-safe five-signal logistic-regression fusion and reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


SHARED_FEATURES = ["zlib_calibrated_mean", "min_k5_calibrated_mean"]
FULL_FEATURES = [
    *SHARED_FEATURES,
    "student_drift_mean",
    "teacher_align_reverse_mean",
    "entropy_teacher_gap_gain_mean",
]
DISPLAY_NAMES = {
    "zlib_calibrated_mean": "Zlib",
    "min_k5_calibrated_mean": "Min-k",
    "student_drift_mean": "SD",
    "teacher_align_reverse_mean": "TAG",
    "entropy_teacher_gap_gain_mean": "TAEG",
}


@dataclass(frozen=True)
class FusionSpec:
    name: str
    features: tuple[str, ...]


def normalize_labels(values) -> np.ndarray:
    series = pd.Series(values)
    if pd.api.types.is_numeric_dtype(series):
        labels = series.astype(int).to_numpy()
    else:
        mapping = {
            "member": 1,
            "non-member": 0,
            "non_member": 0,
            "nonmember": 0,
            "1": 1,
            "0": 0,
        }
        normalized = series.astype(str).str.strip().str.lower()
        unknown = sorted(set(normalized) - set(mapping))
        if unknown:
            raise ValueError(f"Unknown labels: {unknown}")
        labels = normalized.map(mapping).astype(int).to_numpy()
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"Expected both labels 0 and 1, got {sorted(np.unique(labels))}")
    return labels


def tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> tuple[float, float]:
    indices = np.where(fpr <= target)[0]
    if not len(indices):
        return 0.0, 0.0
    index = int(indices[-1])
    return float(tpr[index]), float(fpr[index])


def metrics_for_score(y: np.ndarray, score: np.ndarray, name: str, orient: bool) -> dict:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    finite = np.isfinite(score)
    y = y[finite]
    score = score[finite]
    if len(y) < 4 or len(np.unique(y)) < 2:
        raise ValueError(f"Not enough valid rows for {name}")

    raw_auc = float(roc_auc_score(y, score))
    direction = "higher=member"
    if orient and raw_auc < 0.5:
        score = -score
        direction = "lower=member"
    auc = float(roc_auc_score(y, score))
    fpr, tpr, thresholds = roc_curve(y, score)
    best = int(np.argmax(tpr - fpr))
    prediction = (score >= thresholds[best]).astype(int)
    row = {
        "feature": name,
        "auc": auc,
        "raw_auc": raw_auc,
        "direction": direction,
        "best_balanced_acc": float(balanced_accuracy_score(y, prediction)),
        "youden_threshold": float(thresholds[best]),
        "pauc_1pct_standardized": float(roc_auc_score(y, score, max_fpr=0.01)),
        "pauc_5pct_standardized": float(roc_auc_score(y, score, max_fpr=0.05)),
        "n": int(len(y)),
        "n_member": int(y.sum()),
        "n_nonmember": int((1 - y).sum()),
    }
    for target in [0.001, 0.005, 0.01, 0.02, 0.05]:
        tpr_value, actual = tpr_at_fpr(fpr, tpr, target)
        row[f"tpr_at_fpr_{target}"] = tpr_value
        row[f"actual_fpr_{target}"] = actual
    return row


def discover_specs(frame: pd.DataFrame) -> list[FusionSpec]:
    specs = []
    if all(column in frame for column in FULL_FEATURES):
        specs.append(FusionSpec("five_signal_whitebox_logreg_oof", tuple(FULL_FEATURES)))

    suffix = "_student_drift_mean"
    prefixes = sorted(column[: -len(suffix)] for column in frame if column.endswith(suffix))
    for prefix in prefixes:
        if prefix == "":
            continue
        features = (
            *SHARED_FEATURES,
            f"{prefix}_student_drift_mean",
            f"{prefix}_teacher_align_reverse_mean",
            f"{prefix}_entropy_teacher_gap_gain_mean",
        )
        if all(column in frame for column in features):
            specs.append(FusionSpec(f"{prefix}_five_signal_logreg_oof", tuple(features)))
    return specs


def repeated_crossfit(
    frame: pd.DataFrame,
    y: np.ndarray,
    spec: FusionSpec,
    seeds: list[int],
    folds: int,
    c_value: float,
) -> tuple[np.ndarray, list[dict]]:
    x = frame.loc[:, spec.features].to_numpy(dtype=float)
    if not np.all(np.isfinite(x)):
        bad = int((~np.all(np.isfinite(x), axis=1)).sum())
        raise ValueError(f"{spec.name}: {bad} rows contain non-finite five-signal features")

    repeated = []
    coefficient_rows = []
    for seed in seeds:
        split_count = min(folds, int((y == 0).sum()), int((y == 1).sum()))
        if split_count < 2:
            raise ValueError(f"{spec.name}: insufficient class counts for cross-fitting")
        cv = StratifiedKFold(n_splits=split_count, shuffle=True, random_state=seed)
        output = np.full(len(y), np.nan, dtype=float)
        for fold, (train_index, valid_index) in enumerate(cv.split(x, y)):
            scaler = StandardScaler()
            train_x = scaler.fit_transform(x[train_index])
            valid_x = scaler.transform(x[valid_index])
            model = LogisticRegression(
                C=c_value,
                max_iter=5000,
                class_weight="balanced",
                solver="lbfgs",
                random_state=seed,
            )
            model.fit(train_x, y[train_index])
            output[valid_index] = model.predict_proba(valid_x)[:, 1]
            for feature, coefficient, mean, scale in zip(
                spec.features, model.coef_[0], scaler.mean_, scaler.scale_
            ):
                coefficient_rows.append(
                    {
                        "fusion": spec.name,
                        "seed": seed,
                        "fold": fold,
                        "feature": feature,
                        "display_feature": display_feature(feature),
                        "standardized_coefficient": float(coefficient),
                        "training_mean": float(mean),
                        "training_scale": float(scale),
                        "intercept": float(model.intercept_[0]),
                    }
                )
        if not np.all(np.isfinite(output)):
            raise RuntimeError(f"{spec.name}: incomplete out-of-fold predictions for seed {seed}")
        repeated.append(output)
    return np.mean(np.stack(repeated, axis=0), axis=0), coefficient_rows


def display_feature(feature: str) -> str:
    for suffix, display in DISPLAY_NAMES.items():
        if feature == suffix or feature.endswith("_" + suffix):
            return display
    return feature


def fit_final_model(
    frame: pd.DataFrame,
    y: np.ndarray,
    spec: FusionSpec,
    c_value: float,
) -> dict:
    x = frame.loc[:, spec.features].to_numpy(dtype=float)
    scaler = StandardScaler()
    standardized = scaler.fit_transform(x)
    model = LogisticRegression(
        C=c_value,
        max_iter=5000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=0,
    )
    model.fit(standardized, y)
    return {
        "fusion": spec.name,
        "features": list(spec.features),
        "display_features": [display_feature(feature) for feature in spec.features],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "standardized_coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "C": c_value,
        "note": "Deployment fit on all rows; reported metrics use repeated out-of-fold scores.",
    }


def evaluate_and_write(
    frame: pd.DataFrame,
    output_dir: Path,
    seed: int,
    repeats: int,
    folds: int,
    c_value: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y = normalize_labels(frame["label"])
    seeds = [seed + 1000 * repeat for repeat in range(repeats)]
    specs = discover_specs(frame)
    if not specs:
        raise ValueError("No complete five-signal white-box or top-k feature set was found")

    metrics = []
    coefficients = []
    final_models = []
    seen_single = set()
    for spec in specs:
        for feature in spec.features:
            if feature in seen_single:
                continue
            seen_single.add(feature)
            row = metrics_for_score(y, frame[feature].to_numpy(dtype=float), feature, orient=True)
            row["metric_type"] = "single_signal_diagnostic"
            metrics.append(row)

        score, rows = repeated_crossfit(frame, y, spec, seeds, folds, c_value)
        frame[spec.name] = score
        row = metrics_for_score(y, score, spec.name, orient=False)
        row["metric_type"] = "five_signal_logreg_oof"
        row["combined_features"] = "+".join(spec.features)
        row["cv_seeds"] = "+".join(map(str, seeds))
        row["cv_folds"] = folds
        row["logreg_C"] = c_value
        metrics.append(row)
        coefficients.extend(rows)
        final_models.append(fit_final_model(frame, y, spec, c_value))

    metrics_frame = pd.DataFrame(metrics)
    coefficient_frame = pd.DataFrame(coefficients)
    coefficient_summary = (
        coefficient_frame.groupby(["fusion", "feature", "display_feature"], as_index=False)
        .agg(
            coefficient_mean=("standardized_coefficient", "mean"),
            coefficient_std=("standardized_coefficient", "std"),
            coefficient_min=("standardized_coefficient", "min"),
            coefficient_max=("standardized_coefficient", "max"),
            fits=("standardized_coefficient", "size"),
        )
    )

    frame.to_csv(output_dir / "features_with_five_signal_oof.csv", index=False)
    metrics_frame.to_csv(output_dir / "five_signal_metrics.csv", index=False)
    coefficient_frame.to_csv(output_dir / "five_signal_logreg_fold_coefficients.csv", index=False)
    coefficient_summary.to_csv(output_dir / "five_signal_logreg_coefficient_summary.csv", index=False)
    (output_dir / "five_signal_logreg_final_models.json").write_text(
        json.dumps(final_models, indent=2), encoding="utf-8"
    )
    return frame, metrics_frame, coefficient_summary
