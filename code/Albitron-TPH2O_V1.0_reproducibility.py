# -*- coding: utf-8 -*-
# Copyright (c) 2026 Bowei Yang
# SPDX-License-Identifier: MIT
"""
Albitron-TPH2O V1.0 reproducibility and paired-ablation workflow.

This script reproduces the controlled analyses used to evaluate natural-sample
model selection, study-information effects, selected ensemble components,
direct-versus-chain controls, feature-block tests, and applicability reliability.

Author: Bowei Yang
License: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTION = REPO_ROOT / "results" / "prediction"
DEFAULT_SUPPORT = REPO_ROOT / "results" / "support"
DEFAULT_DATA = REPO_ROOT / "data" / "Table_SS1_calibration_database.csv"
DEFAULT_MODEL_CODE = REPO_ROOT / "code" / "Albitron-TPH2O_V1.0_model.py"
DEFAULT_OUT = REPO_ROOT / "results" / "reproducibility"

TARGETS = ("T", "P", "H2O")
HEADS = ("archive", "natural")
ALL_BRANCHES = ["hgb_ref", "et_ref", "hgb_chem", "et_chem", "cat_ref", "cat_drop40"]
CHEM_BRANCHES = ["hgb_chem", "et_chem"]
SOURCE_BRANCHES = ["hgb_ref", "et_ref", "cat_ref"]
NO_DROPOUT_BRANCHES = ["hgb_ref", "et_ref", "hgb_chem", "et_chem", "cat_ref"]
TREE_ONLY_BRANCHES = ["hgb_ref", "et_ref", "hgb_chem", "et_chem"]
ET_BRANCHES = ["et_ref", "et_chem"]
SEED = 42


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------
def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("albitron_reproducibility_v1")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(out_dir / "00_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rmse(y: Sequence[float], p: Sequence[float]) -> float:
    return float(np.sqrt(mean_squared_error(np.asarray(y, float), np.asarray(p, float))))


def metric_dict(y: Sequence[float], p: Sequence[float]) -> Dict[str, float]:
    yy = np.asarray(y, float)
    pp = np.asarray(p, float)
    resid = pp - yy
    return {
        "n": int(len(yy)),
        "RMSE": rmse(yy, pp),
        "MAE": float(mean_absolute_error(yy, pp)),
        "R2": float(r2_score(yy, pp)),
        "MBE": float(np.mean(resid)),
        "median_residual": float(np.median(resid)),
        "residual_IQR": float(np.quantile(resid, 0.75) - np.quantile(resid, 0.25)),
        "abs_error_p95": float(np.quantile(np.abs(resid), 0.95)),
    }


def safe_spearman(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, float)
    bb = np.asarray(b, float)
    ok = np.isfinite(aa) & np.isfinite(bb)
    if ok.sum() < 3 or np.nanstd(aa[ok]) == 0 or np.nanstd(bb[ok]) == 0:
        return float("nan")
    return float(spearmanr(aa[ok], bb[ok]).statistic)


def read_required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_code(requested: Path, script_dir: Path) -> Path:
    candidates = [
        requested,
        script_dir / "Albitron-TPH2O_V1.0_model.py",
        Path.cwd() / "code" / "Albitron-TPH2O_V1.0_model.py",
    ]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        "Could not find Albitron-TPH2O_V1.0_model.py. "
        "Pass it explicitly with --model-code."
    )


def import_model_module(path: Path) -> Any:
    name = "albitron_v1_model_imported"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def validate_inputs(prediction_dir: Path, support_dir: Path, require_support: bool = True) -> None:
    required_prediction = [
        "10_sample_group_oof_predictions.csv",
        "20_ref_holdout_oof_predictions.csv",
        "30_all_primary_metrics.csv",
        "01_manifest.json",
    ]
    for name in required_prediction:
        if not (prediction_dir / name).exists():
            raise FileNotFoundError(prediction_dir / name)
    if require_support:
        for name in ["04_support_oof_sample_group.csv", "05_support_oof_complete_ref_holdout.csv"]:
            if not (support_dir / name).exists():
                raise FileNotFoundError(support_dir / name)

    manifest = load_json(prediction_dir / "01_manifest.json")
    profile_name = str(manifest.get("profile", {}).get("name", manifest.get("profile", "")))
    if profile_name and profile_name != "full":
        raise RuntimeError(
            f"Prediction results profile is {profile_name!r}, not 'full'."
        )


# -----------------------------------------------------------------------------
# Group bootstrap and primary residual diagnostics
# -----------------------------------------------------------------------------
def grouped_bootstrap_metrics(
    df: pd.DataFrame,
    obs_col: str,
    pred_col: str,
    group_col: str,
    repeats: int,
    seed: int,
) -> Dict[str, float]:
    groups = df[group_col].astype(str).to_numpy()
    unique = np.unique(groups)
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    rmse_values: List[float] = []
    mae_values: List[float] = []
    mbe_values: List[float] = []
    y_all = df[obs_col].to_numpy(float)
    p_all = df[pred_col].to_numpy(float)
    for _ in range(repeats):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_group[g] for g in sampled])
        y = y_all[idx]
        p = p_all[idx]
        rmse_values.append(rmse(y, p))
        mae_values.append(float(mean_absolute_error(y, p)))
        mbe_values.append(float(np.mean(p - y)))

    def qs(values: Sequence[float]) -> Tuple[float, float, float]:
        arr = np.asarray(values, float)
        return float(np.median(arr)), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    rm, rlo, rhi = qs(rmse_values)
    mm, mlo, mhi = qs(mae_values)
    bm, blo, bhi = qs(mbe_values)
    return {
        "bootstrap_repeats": repeats,
        "bootstrap_group_count": int(len(unique)),
        "RMSE_bootstrap_median": rm,
        "RMSE_CI_2_5": rlo,
        "RMSE_CI_97_5": rhi,
        "MAE_bootstrap_median": mm,
        "MAE_CI_2_5": mlo,
        "MAE_CI_97_5": mhi,
        "MBE_bootstrap_median": bm,
        "MBE_CI_2_5": blo,
        "MBE_CI_97_5": bhi,
    }


def paired_group_bootstrap_rmse_difference(
    df: pd.DataFrame,
    obs_col: str,
    candidate_col: str,
    reference_col: str,
    group_col: str,
    repeats: int,
    seed: int,
) -> Dict[str, Any]:
    """Paired group bootstrap for two predictions evaluated on identical rows.

    Positive RMSE_gain values mean the candidate has lower RMSE than the
    reference. Resampling is performed at Sample or Ref level, preserving the
    paired nature of the comparison within every bootstrap replicate.
    """
    required = [obs_col, candidate_col, reference_col, group_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns for paired bootstrap: {missing}")

    work = df[required].copy()
    finite = (
        np.isfinite(work[obs_col].to_numpy(float))
        & np.isfinite(work[candidate_col].to_numpy(float))
        & np.isfinite(work[reference_col].to_numpy(float))
    )
    work = work.loc[finite].reset_index(drop=True)
    groups = work[group_col].astype(str).to_numpy()
    unique = np.unique(groups)
    if len(unique) < 2:
        raise ValueError(f"Need at least two {group_col} groups for paired bootstrap.")
    index_by_group = {g: np.flatnonzero(groups == g) for g in unique}
    y_all = work[obs_col].to_numpy(float)
    cand_all = work[candidate_col].to_numpy(float)
    ref_all = work[reference_col].to_numpy(float)

    candidate_rmse = rmse(y_all, cand_all)
    reference_rmse = rmse(y_all, ref_all)
    point_gain = reference_rmse - candidate_rmse
    point_relative = point_gain / reference_rmse if reference_rmse > 0 else np.nan

    rng = np.random.default_rng(seed)
    gains: List[float] = []
    relative_gains: List[float] = []
    candidate_values: List[float] = []
    reference_values: List[float] = []
    for _ in range(repeats):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([index_by_group[g] for g in sampled])
        cand_rmse = rmse(y_all[idx], cand_all[idx])
        ref_rmse = rmse(y_all[idx], ref_all[idx])
        gain = ref_rmse - cand_rmse
        candidate_values.append(cand_rmse)
        reference_values.append(ref_rmse)
        gains.append(gain)
        relative_gains.append(gain / ref_rmse if ref_rmse > 0 else np.nan)

    gain_arr = np.asarray(gains, float)
    rel_arr = np.asarray(relative_gains, float)
    cand_arr = np.asarray(candidate_values, float)
    ref_arr = np.asarray(reference_values, float)
    rel_arr = rel_arr[np.isfinite(rel_arr)]
    lo = float(np.quantile(gain_arr, 0.025))
    hi = float(np.quantile(gain_arr, 0.975))
    if lo > 0:
        status = "candidate_better"
    elif hi < 0:
        status = "reference_better"
    else:
        status = "interval_overlaps_zero"

    return {
        "n_rows": int(len(work)),
        "n_groups": int(len(unique)),
        "grouping": group_col,
        "bootstrap_repeats": int(repeats),
        "candidate_RMSE": candidate_rmse,
        "reference_RMSE": reference_rmse,
        "RMSE_gain_reference_minus_candidate": point_gain,
        "relative_gain_vs_reference": point_relative,
        "candidate_RMSE_bootstrap_median": float(np.median(cand_arr)),
        "reference_RMSE_bootstrap_median": float(np.median(ref_arr)),
        "RMSE_gain_bootstrap_median": float(np.median(gain_arr)),
        "RMSE_gain_CI_2_5": lo,
        "RMSE_gain_CI_97_5": hi,
        "relative_gain_bootstrap_median": float(np.median(rel_arr)),
        "relative_gain_CI_2_5": float(np.quantile(rel_arr, 0.025)),
        "relative_gain_CI_97_5": float(np.quantile(rel_arr, 0.975)),
        "probability_candidate_lower_RMSE": float(np.mean(gain_arr > 0)),
        "evidence_status": status,
    }


def meta_ablation_paired_bootstrap(
    meta_oof: pd.DataFrame,
    repeats: int,
) -> pd.DataFrame:
    """Paired Sample-bootstrap for the manuscript's core meta-ablations."""
    comparisons = [
        (
            "archive_source_information",
            "source_aware_only_archive",
            "chemistry_only_archive",
            "Value of source-aware experts for archive interpolation",
        ),
        (
            "archive_mixed_expert_increment",
            "full_mixed_archive",
            "source_aware_only_archive",
            "Increment of mixed experts beyond source-aware experts in archive mode",
        ),
        (
            "deployment_specific_head",
            "deployment_specific_natural_head",
            "archive_head_applied_to_zero_source",
            "Deployment-specific natural head versus reusing the archive head",
        ),
        (
            "natural_mixed_vs_chemistry_only",
            "deployment_specific_natural_head",
            "chemistry_only_natural",
            "Mixed natural head versus chemistry-only natural experts",
        ),
        (
            "natural_mixed_vs_source_aware_only",
            "deployment_specific_natural_head",
            "source_aware_only_natural",
            "Mixed natural head versus source-aware-only natural experts",
        ),
        (
            "ref_dropout_increment",
            "deployment_specific_natural_head",
            "full_without_drop40_natural",
            "Increment provided by the 40 percent reference-dropout expert",
        ),
    ]
    rows: List[Dict[str, Any]] = []
    for comparison_id, candidate, reference, question in comparisons:
        for target in TARGETS:
            row: Dict[str, Any] = {
                "comparison_id": comparison_id,
                "scientific_question": question,
                "target": target,
                "candidate": candidate,
                "reference": reference,
                "positive_gain_means": "candidate_has_lower_RMSE",
            }
            row.update(
                paired_group_bootstrap_rmse_difference(
                    meta_oof,
                    f"{target}_obs",
                    f"{candidate}_{target}",
                    f"{reference}_{target}",
                    "Sample",
                    repeats,
                    SEED + len(rows) * 19,
                )
            )
            rows.append(row)
    return pd.DataFrame(rows)


def primary_bootstrap_table(
    sample_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    repeats: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for validation, df, group_col in [
        ("sample_group", sample_df, "Sample"),
        ("cross_study_transfer", ref_df, "Ref"),
    ]:
        for head in HEADS:
            for target in TARGETS:
                obs = f"{target}_obs"
                pred = f"{target}_{head}_pred"
                row: Dict[str, Any] = {
                    "validation": validation,
                    "head": head,
                    "target": target,
                    "grouping": group_col,
                }
                row.update(metric_dict(df[obs], df[pred]))
                row.update(
                    grouped_bootstrap_metrics(
                        df, obs, pred, group_col, repeats, SEED + len(rows) * 13
                    )
                )
                rows.append(row)
    return pd.DataFrame(rows)


def residual_diagnostics_table(sample_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for validation, df in [("sample_group", sample_df), ("cross_study_transfer", ref_df)]:
        for head in HEADS:
            for target in TARGETS:
                obs = df[f"{target}_obs"].to_numpy(float)
                pred = df[f"{target}_{head}_pred"].to_numpy(float)
                residual = pred - obs
                reg = LinearRegression().fit(obs.reshape(-1, 1), pred)
                rows.append(
                    {
                        "validation": validation,
                        "head": head,
                        "target": target,
                        **metric_dict(obs, pred),
                        "prediction_vs_observed_slope": float(reg.coef_[0]),
                        "prediction_vs_observed_intercept": float(reg.intercept_),
                        "spearman_residual_vs_observed": safe_spearman(residual, obs),
                        "spearman_abs_error_vs_observed": safe_spearman(np.abs(residual), obs),
                    }
                )
    return pd.DataFrame(rows)


def fold_metrics_table(sample_df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for validation, df in [("sample_group", sample_df), ("cross_study_transfer", ref_df)]:
        for fold, sub in df.groupby("outer_fold", sort=True):
            for head in HEADS:
                for target in TARGETS:
                    rows.append(
                        {
                            "validation": validation,
                            "outer_fold": int(fold),
                            "head": head,
                            "target": target,
                            **metric_dict(sub[f"{target}_obs"], sub[f"{target}_{head}_pred"]),
                        }
                    )
    return pd.DataFrame(rows)


def deployment_penalty_table(primary: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for target in TARGETS:
        s_arch = primary.query("validation == 'sample_group' and head == 'archive' and target == @target").iloc[0]
        s_nat = primary.query("validation == 'sample_group' and head == 'natural' and target == @target").iloc[0]
        r_nat = primary.query("validation == 'cross_study_transfer' and head == 'natural' and target == @target").iloc[0]
        rows.append(
            {
                "target": target,
                "archive_RMSE": s_arch.RMSE,
                "zero_source_natural_RMSE": s_nat.RMSE,
                "cross_study_natural_RMSE": r_nat.RMSE,
                "deployment_penalty_absolute": s_nat.RMSE - s_arch.RMSE,
                "deployment_penalty_relative": (s_nat.RMSE - s_arch.RMSE) / s_arch.RMSE,
                "cross_study_penalty_absolute": r_nat.RMSE - s_nat.RMSE,
                "cross_study_penalty_relative": (r_nat.RMSE - s_nat.RMSE) / s_nat.RMSE,
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Cross-fitted OOF meta-ablation
# -----------------------------------------------------------------------------
def branch_matrix(df: pd.DataFrame, target: str, head: str, branches: Sequence[str]) -> np.ndarray:
    cols = [f"{target}_{head}_{b}" for b in branches]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing branch columns: {missing}")
    return df[cols].to_numpy(float)


def crossfit_meta_variant(
    df: pd.DataFrame,
    model_mod: Any,
    profile: Any,
    target: str,
    train_head: str,
    apply_head: str,
    branches: Sequence[str],
    group_col: str,
) -> Tuple[np.ndarray, pd.DataFrame]:
    y = df[f"{target}_obs"].to_numpy(float)
    z_train_all = branch_matrix(df, target, train_head, branches)
    z_apply_all = branch_matrix(df, target, apply_head, branches)
    fold_ids = df["outer_fold"].to_numpy(int)
    pred = np.full(len(df), np.nan)
    audits: List[Dict[str, Any]] = []
    for fold in np.unique(fold_ids):
        tr = fold_ids != fold
        va = fold_ids == fold
        blend, audit = model_mod.fit_robust_blend(
            z_train_all[tr],
            y[tr],
            df.loc[tr, group_col].astype(str).to_numpy(),
            list(branches),
            target,
            profile,
        )
        pred[va] = blend.predict(z_apply_all[va])
        audits.append(
            {
                "outer_fold": int(fold),
                "target": target,
                "train_head": train_head,
                "apply_head": apply_head,
                "branches": ";".join(branches),
                **audit,
            }
        )
    return pred, pd.DataFrame(audits)


def meta_ablation_table(sample_df: pd.DataFrame, model_mod: Any, profile: Any) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    variants = [
        ("chemistry_only_archive", "archive", "archive", CHEM_BRANCHES),
        ("source_aware_only_archive", "archive", "archive", SOURCE_BRANCHES),
        ("full_mixed_archive", "archive", "archive", ALL_BRANCHES),
        ("chemistry_only_natural", "natural", "natural", CHEM_BRANCHES),
        ("source_aware_only_natural", "natural", "natural", SOURCE_BRANCHES),
        ("full_without_drop40_natural", "natural", "natural", NO_DROPOUT_BRANCHES),
        ("tree_only_mixed_natural", "natural", "natural", TREE_ONLY_BRANCHES),
        ("archive_head_applied_to_zero_source", "archive", "natural", ALL_BRANCHES),
        ("deployment_specific_natural_head", "natural", "natural", ALL_BRANCHES),
    ]
    pred_out = sample_df[["Ref", "Sample", "outer_fold"] + [f"{t}_obs" for t in TARGETS]].copy()
    metric_rows: List[Dict[str, Any]] = []
    audits: List[pd.DataFrame] = []
    for variant, train_head, apply_head, branches in variants:
        for target in TARGETS:
            pred, audit = crossfit_meta_variant(
                sample_df, model_mod, profile, target, train_head, apply_head, branches, "Sample"
            )
            pred_out[f"{variant}_{target}"] = pred
            metric_rows.append(
                {
                    "variant": variant,
                    "target": target,
                    "train_head": train_head,
                    "apply_head": apply_head,
                    "branches": ";".join(branches),
                    "analysis_level": "cross_fitted_meta_head_on_release_branch_OOF",
                    **metric_dict(sample_df[f"{target}_obs"], pred),
                }
            )
            audit.insert(0, "variant", variant)
            audits.append(audit)

    # Archived reference outputs are kept separate from recalculated results
    # into the controlled meta-ablation comparisons.
    for head in HEADS:
        for target in TARGETS:
            metric_rows.append(
                {
                    "variant": f"release_V1_0_{head}_output",
                    "target": target,
                    "train_head": head,
                    "apply_head": head,
                    "branches": "release_selected_branches",
                    "analysis_level": "release_nested_output_reference",
                    **metric_dict(sample_df[f"{target}_obs"], sample_df[f"{target}_{head}_pred"]),
                }
            )
    return pd.DataFrame(metric_rows), pred_out, pd.concat(audits, ignore_index=True)


# -----------------------------------------------------------------------------
# Support component ablation
# -----------------------------------------------------------------------------
def classify_percentiles(coverage_pct: np.ndarray, spread_pct: Optional[np.ndarray]) -> np.ndarray:
    c = np.asarray(coverage_pct, float)
    if spread_pct is None:
        constrained = c <= 75.0
        conditional = (c <= 95.0) & ~constrained
    else:
        s = np.asarray(spread_pct, float)
        constrained = (c <= 75.0) & (s <= 75.0)
        conditional = (c <= 95.0) & (s <= 95.0) & ~constrained
    out = np.full(len(c), "Low", dtype=object)
    out[conditional] = "Intermediate"
    out[constrained] = "High"
    return out


def support_component_analysis(
    support_sample: pd.DataFrame,
    support_ref: pd.DataFrame,
    bootstrap_repeats: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    reliability_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []
    bootstrap_rows: List[Dict[str, Any]] = []
    order = ["High", "Intermediate", "Low"]

    for validation, df, group_col in [
        ("sample_group", support_sample, "Sample"),
        ("cross_study_transfer", support_ref, "Ref"),
    ]:
        coverage = df["archive_coverage_index"].to_numpy(float)
        coverage_pct = df["cross_ref_knn_distance_percentile"].to_numpy(float)
        for head in HEADS:
            for target in TARGETS:
                obs = df[f"{target}_obs"].to_numpy(float)
                pred = df[f"{target}_{head}_pred"].to_numpy(float)
                abs_err = np.abs(pred - obs)
                stability = df[f"model_stability_index_{target}"].to_numpy(float)
                spread_pct = df[f"branch_iqr_percentile_{target}"].to_numpy(float)
                combined = df[f"support_index_{target}"].to_numpy(float)
                components = {
                    "coverage_only": coverage,
                    "disagreement_only": stability,
                    "combined": combined,
                }
                for name, values in components.items():
                    reliability_rows.append(
                        {
                            "validation": validation,
                            "head": head,
                            "target": target,
                            "component": name,
                            "n": len(df),
                            "spearman_component_vs_abs_error": safe_spearman(values, abs_err),
                        }
                    )
                    # Grouped bootstrap for every component, not only combined.
                    temp = pd.DataFrame({"value": values, "abs_err": abs_err, group_col: df[group_col].astype(str)})
                    unique = temp[group_col].unique()
                    index_by_group = {g: np.flatnonzero(temp[group_col].to_numpy() == g) for g in unique}
                    rng = np.random.default_rng(SEED + len(bootstrap_rows) * 17)
                    vals: List[float] = []
                    for _ in range(bootstrap_repeats):
                        sampled = rng.choice(unique, size=len(unique), replace=True)
                        idx = np.concatenate([index_by_group[g] for g in sampled])
                        vals.append(safe_spearman(temp.value.to_numpy()[idx], temp.abs_err.to_numpy()[idx]))
                    arr = np.asarray([v for v in vals if np.isfinite(v)], float)
                    bootstrap_rows.append(
                        {
                            "validation": validation,
                            "head": head,
                            "target": target,
                            "component": name,
                            "grouping": group_col,
                            "bootstrap_valid": int(len(arr)),
                            "spearman_point": safe_spearman(values, abs_err),
                            "spearman_bootstrap_median": float(np.median(arr)),
                            "spearman_CI_2_5": float(np.quantile(arr, 0.025)),
                            "spearman_CI_97_5": float(np.quantile(arr, 0.975)),
                        }
                    )

                classes = {
                    "coverage_only": classify_percentiles(coverage_pct, None),
                    "disagreement_only": classify_percentiles(spread_pct, None),
                    "combined": classify_percentiles(coverage_pct, spread_pct),
                }
                for component, cls in classes.items():
                    for label in order:
                        mask = cls == label
                        if not np.any(mask):
                            continue
                        class_rows.append(
                            {
                                "validation": validation,
                                "head": head,
                                "target": target,
                                "component": component,
                                "applicability_stratum": label,
                                "n": int(mask.sum()),
                                "fraction": float(mask.mean()),
                                **metric_dict(obs[mask], pred[mask]),
                            }
                        )
    return pd.DataFrame(reliability_rows), pd.DataFrame(class_rows), pd.DataFrame(bootstrap_rows)


# -----------------------------------------------------------------------------
# Representative ET retraining: direct vs chain and feature-block sensitivity
# -----------------------------------------------------------------------------
def direct_branch_outer_prediction(
    model_mod: Any,
    spec: Any,
    chem_train: pd.DataFrame,
    refs_train: pd.Series,
    groups_train: np.ndarray,
    y_train: Mapping[str, np.ndarray],
    chem_test: pd.DataFrame,
    refs_test: pd.Series,
    profile: Any,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    splits = model_mod.make_group_splits(groups_train, profile.inner_splits)
    fold_ids = model_mod.fold_id_from_splits(len(chem_train), splits)
    test_true: Dict[str, np.ndarray] = {}
    test_zero: Dict[str, np.ndarray] = {}
    for stage_i, target in enumerate(TARGETS):
        raw_true = np.full(len(chem_train), np.nan)
        raw_zero = np.full(len(chem_train), np.nan)
        for inner_i, (tr, va) in enumerate(splits):
            mdl = model_mod.fit_stage_model(
                spec,
                target,
                chem_train.iloc[tr].reset_index(drop=True),
                refs_train.iloc[tr].reset_index(drop=True),
                np.asarray(y_train[target])[tr],
                profile,
                seed + stage_i * 10000 + inner_i * 101,
            )
            raw_true[va] = mdl.predict(
                chem_train.iloc[va].reset_index(drop=True),
                refs_train.iloc[va].reset_index(drop=True),
                zero_ref=False,
            )
            raw_zero[va] = mdl.predict(
                chem_train.iloc[va].reset_index(drop=True),
                refs_train.iloc[va].reset_index(drop=True),
                zero_ref=True,
            )

        calibrator: Optional[Any] = None
        if target in {"P", "H2O"}:
            _, _, calibrator = model_mod.crossfit_isotonic(
                raw_true, raw_zero, np.asarray(y_train[target]), fold_ids
            )

        full_model = model_mod.fit_stage_model(
            spec,
            target,
            chem_train.reset_index(drop=True),
            refs_train.reset_index(drop=True),
            np.asarray(y_train[target]),
            profile,
            seed + stage_i * 10000 + 999,
        )
        p_true = full_model.predict(chem_test.reset_index(drop=True), refs_test.reset_index(drop=True), zero_ref=False)
        p_zero = full_model.predict(chem_test.reset_index(drop=True), refs_test.reset_index(drop=True), zero_ref=True)
        if calibrator is not None:
            p_true = calibrator.transform(p_true)
            p_zero = calibrator.transform(p_zero)
        if target == "H2O":
            hi = float(np.nanmax(y_train[target]) + 0.25)
            p_true = np.clip(p_true, 0.0, hi)
            p_zero = np.clip(p_zero, 0.0, hi)
        test_true[target] = np.asarray(p_true, float)
        test_zero[target] = np.asarray(p_zero, float)
    return test_true, test_zero


def run_direct_chain_experiment(
    model_mod: Any,
    pairs: pd.DataFrame,
    chem: pd.DataFrame,
    profile: Any,
    out_dir: Path,
    logger: logging.Logger,
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    oof_path = out_dir / "20_direct_vs_chain_oof.csv"
    existing = pd.read_csv(oof_path) if resume and oof_path.exists() else pd.DataFrame()
    done = set()
    if not existing.empty:
        done = set(zip(existing["branch"].astype(str), existing["architecture"].astype(str), existing["outer_fold"].astype(int)))
    rows: List[pd.DataFrame] = [existing] if not existing.empty else []

    splits = model_mod.make_group_splits(pairs["Sample"].astype(str).to_numpy(), profile.outer_splits)
    y_all = {t: pairs[model_mod.TARGET_COLUMN[t]].to_numpy(float) for t in TARGETS}
    specs = [
        model_mod.BranchSpec("et_ref", "et", True, 0.0),
        model_mod.BranchSpec("et_chem", "et", False, 0.0),
    ]

    for spec in specs:
        for outer_fold, (tr, va) in enumerate(splits):
            for architecture in ["direct", "chain"]:
                key = (spec.name, architecture, outer_fold)
                if key in done:
                    logger.info("Skip completed direct-chain %s", key)
                    continue
                logger.info("Direct-chain branch=%s architecture=%s fold=%d", spec.name, architecture, outer_fold)
                chem_tr = chem.iloc[tr].reset_index(drop=True)
                chem_va = chem.iloc[va].reset_index(drop=True)
                refs_tr = pairs.iloc[tr]["Ref"].astype(str).reset_index(drop=True)
                refs_va = pairs.iloc[va]["Ref"].astype(str).reset_index(drop=True)
                groups_tr = pairs.iloc[tr]["Sample"].astype(str).to_numpy()
                y_tr = {t: y_all[t][tr] for t in TARGETS}
                if architecture == "chain":
                    result = model_mod.fit_branch_chain(
                        spec,
                        chem_tr,
                        refs_tr,
                        groups_tr,
                        y_tr,
                        chem_va,
                        refs_va,
                        profile,
                        SEED + outer_fold * 1000,
                        logger,
                    )
                    pred_true, pred_zero = result.test_true, result.test_zero
                else:
                    pred_true, pred_zero = direct_branch_outer_prediction(
                        model_mod,
                        spec,
                        chem_tr,
                        refs_tr,
                        groups_tr,
                        y_tr,
                        chem_va,
                        refs_va,
                        profile,
                        SEED + outer_fold * 1000,
                    )
                part = pd.DataFrame(
                    {
                        "row_id": va,
                        "Ref": pairs.iloc[va]["Ref"].astype(str).to_numpy(),
                        "Sample": pairs.iloc[va]["Sample"].astype(str).to_numpy(),
                        "outer_fold": outer_fold,
                        "branch": spec.name,
                        "architecture": architecture,
                    }
                )
                for target in TARGETS:
                    part[f"{target}_obs"] = y_all[target][va]
                    part[f"{target}_archive_pred"] = pred_true[target]
                    part[f"{target}_natural_pred"] = pred_zero[target]
                rows.append(part)
                pd.concat(rows, ignore_index=True).to_csv(oof_path, index=False, encoding="utf-8-sig")
                done.add(key)

    oof = pd.concat(rows, ignore_index=True)
    oof = oof.sort_values(["architecture", "branch", "row_id"]).reset_index(drop=True)
    metric_rows: List[Dict[str, Any]] = []
    for (architecture, branch), sub in oof.groupby(["architecture", "branch"]):
        for head in HEADS:
            for target in TARGETS:
                metric_rows.append(
                    {
                        "architecture": architecture,
                        "branch": branch,
                        "head": head,
                        "target": target,
                        "experiment_scope": "representative_ET_grouped_outer_inner_CV",
                        **metric_dict(sub[f"{target}_obs"], sub[f"{target}_{head}_pred"]),
                    }
                )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "21_direct_vs_chain_metrics.csv", index=False, encoding="utf-8-sig")
    return oof, metrics


def feature_sets(model_mod: Any, pairs: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    full = model_mod.chemistry_feature_df(pairs, clean_femg=True)
    with_femg = model_mod.chemistry_feature_df(pairs, clean_femg=False)
    total_cols = ["total_liq", "deficit_liq", "total_plag", "deficit_plag"]
    return {
        "full_38": full,
        "without_An_obs": full.drop(columns=["An_obs_molpct"]),
        "without_totals_deficits": full.drop(columns=total_cols),
        "stabilized_41_with_FeMg": with_femg,
    }


def run_feature_probe(
    model_mod: Any,
    pairs: pd.DataFrame,
    features: Mapping[str, pd.DataFrame],
    profile: Any,
    out_dir: Path,
    logger: logging.Logger,
    resume: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    oof_path = out_dir / "30_feature_block_probe_oof.csv"
    existing = pd.read_csv(oof_path) if resume and oof_path.exists() else pd.DataFrame()
    done = set()
    if not existing.empty:
        # Migrate the earlier ambiguous label without rerunning completed folds.
        existing["feature_set"] = existing["feature_set"].replace(
            {"legacy_41_with_FeMg": "stabilized_41_with_FeMg"}
        )
        done = set(zip(existing["feature_set"].astype(str), existing["branch"].astype(str), existing["outer_fold"].astype(int)))
    rows: List[pd.DataFrame] = [existing] if not existing.empty else []
    splits = model_mod.make_group_splits(pairs["Sample"].astype(str).to_numpy(), profile.outer_splits)
    y_all = {t: pairs[model_mod.TARGET_COLUMN[t]].to_numpy(float) for t in TARGETS}
    specs = [
        model_mod.BranchSpec("et_ref", "et", True, 0.0),
        model_mod.BranchSpec("et_chem", "et", False, 0.0),
    ]
    for feature_name, chem in features.items():
        for spec in specs:
            for outer_fold, (tr, va) in enumerate(splits):
                key = (feature_name, spec.name, outer_fold)
                if key in done:
                    logger.info("Skip completed feature probe %s", key)
                    continue
                logger.info("Feature probe set=%s branch=%s fold=%d", feature_name, spec.name, outer_fold)
                pred_true, pred_zero = direct_branch_outer_prediction(
                    model_mod,
                    spec,
                    chem.iloc[tr].reset_index(drop=True),
                    pairs.iloc[tr]["Ref"].astype(str).reset_index(drop=True),
                    pairs.iloc[tr]["Sample"].astype(str).to_numpy(),
                    {t: y_all[t][tr] for t in TARGETS},
                    chem.iloc[va].reset_index(drop=True),
                    pairs.iloc[va]["Ref"].astype(str).reset_index(drop=True),
                    profile,
                    SEED + outer_fold * 1000 + list(features).index(feature_name) * 10000,
                )
                part = pd.DataFrame(
                    {
                        "row_id": va,
                        "Ref": pairs.iloc[va]["Ref"].astype(str).to_numpy(),
                        "Sample": pairs.iloc[va]["Sample"].astype(str).to_numpy(),
                        "outer_fold": outer_fold,
                        "feature_set": feature_name,
                        "branch": spec.name,
                    }
                )
                for target in TARGETS:
                    part[f"{target}_obs"] = y_all[target][va]
                    part[f"{target}_archive_pred"] = pred_true[target]
                    part[f"{target}_natural_pred"] = pred_zero[target]
                rows.append(part)
                pd.concat(rows, ignore_index=True).to_csv(oof_path, index=False, encoding="utf-8-sig")
                done.add(key)

    oof = pd.concat(rows, ignore_index=True)
    oof = oof.sort_values(["feature_set", "branch", "row_id"]).reset_index(drop=True)
    # Always rewrite the checkpoint so migrated feature-set labels are persisted.
    oof.to_csv(oof_path, index=False, encoding="utf-8-sig")
    metric_rows: List[Dict[str, Any]] = []
    for (feature_name, branch), sub in oof.groupby(["feature_set", "branch"]):
        for head in HEADS:
            for target in TARGETS:
                metric_rows.append(
                    {
                        "feature_set": feature_name,
                        "branch": branch,
                        "head": head,
                        "target": target,
                        "probe_scope": "representative_direct_ET_not_final_ensemble",
                        **metric_dict(sub[f"{target}_obs"], sub[f"{target}_{head}_pred"]),
                    }
                )
    metrics = pd.DataFrame(metric_rows)

    audit_rows: List[Dict[str, Any]] = []
    for feature_name, x in features.items():
        for col in x.columns:
            vals = x[col].to_numpy(float)
            finite = vals[np.isfinite(vals)]
            audit_rows.append(
                {
                    "feature_set": feature_name,
                    "feature": col,
                    "n": len(vals),
                    "missing": int(np.sum(~np.isfinite(vals))),
                    "min": float(np.min(finite)) if len(finite) else np.nan,
                    "p01": float(np.quantile(finite, 0.01)) if len(finite) else np.nan,
                    "median": float(np.median(finite)) if len(finite) else np.nan,
                    "p99": float(np.quantile(finite, 0.99)) if len(finite) else np.nan,
                    "max": float(np.max(finite)) if len(finite) else np.nan,
                    "abs_gt_1e6": int(np.sum(np.abs(finite) > 1e6)),
                }
            )
    audit = pd.DataFrame(audit_rows)
    metrics.to_csv(out_dir / "31_feature_block_probe_metrics.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(out_dir / "32_feature_numerical_audit.csv", index=False, encoding="utf-8-sig")
    return oof, metrics, audit


def direct_chain_paired_bootstrap(oof: pd.DataFrame, repeats: int) -> pd.DataFrame:
    """Compare chain against direct predictions on identical ET-probe rows."""
    rows: List[Dict[str, Any]] = []
    for branch in sorted(oof["branch"].astype(str).unique()):
        direct = oof[(oof["branch"] == branch) & (oof["architecture"] == "direct")].copy()
        chain = oof[(oof["branch"] == branch) & (oof["architecture"] == "chain")].copy()
        keys = ["row_id", "Ref", "Sample", "outer_fold"]
        merged = direct.merge(chain, on=keys, suffixes=("_direct", "_chain"), validate="one_to_one")
        for head in HEADS:
            for target in TARGETS:
                temp = pd.DataFrame(
                    {
                        "Sample": merged["Sample"],
                        f"{target}_obs": merged[f"{target}_obs_direct"],
                        "candidate": merged[f"{target}_{head}_pred_chain"],
                        "reference": merged[f"{target}_{head}_pred_direct"],
                    }
                )
                row: Dict[str, Any] = {
                    "comparison_id": "chain_vs_direct",
                    "branch": branch,
                    "head": head,
                    "target": target,
                    "candidate": "chain",
                    "reference": "direct",
                    "positive_gain_means": "chain_has_lower_RMSE",
                }
                row.update(
                    paired_group_bootstrap_rmse_difference(
                        temp, f"{target}_obs", "candidate", "reference", "Sample", repeats,
                        SEED + len(rows) * 23,
                    )
                )
                rows.append(row)
    return pd.DataFrame(rows)


def feature_probe_paired_bootstrap(oof: pd.DataFrame, repeats: int) -> pd.DataFrame:
    """Compare the released 38-feature schema with each controlled probe set."""
    work = oof.copy()
    work["feature_set"] = work["feature_set"].replace(
        {"legacy_41_with_FeMg": "stabilized_41_with_FeMg"}
    )
    comparisons = [
        ("full_38_vs_without_An_obs", "full_38", "without_An_obs"),
        ("full_38_vs_without_totals_deficits", "full_38", "without_totals_deficits"),
        ("full_38_vs_stabilized_FeMg_addback", "full_38", "stabilized_41_with_FeMg"),
    ]
    rows: List[Dict[str, Any]] = []
    for comparison_id, candidate_set, reference_set in comparisons:
        for branch in sorted(work["branch"].astype(str).unique()):
            candidate = work[(work["feature_set"] == candidate_set) & (work["branch"] == branch)].copy()
            reference = work[(work["feature_set"] == reference_set) & (work["branch"] == branch)].copy()
            if candidate.empty or reference.empty:
                continue
            keys = ["row_id", "Ref", "Sample", "outer_fold", "branch"]
            merged = candidate.merge(reference, on=keys, suffixes=("_candidate", "_reference"), validate="one_to_one")
            for head in HEADS:
                for target in TARGETS:
                    temp = pd.DataFrame(
                        {
                            "Sample": merged["Sample"],
                            f"{target}_obs": merged[f"{target}_obs_candidate"],
                            "candidate": merged[f"{target}_{head}_pred_candidate"],
                            "reference": merged[f"{target}_{head}_pred_reference"],
                        }
                    )
                    row: Dict[str, Any] = {
                        "comparison_id": comparison_id,
                        "branch": branch,
                        "head": head,
                        "target": target,
                        "candidate": candidate_set,
                        "reference": reference_set,
                        "positive_gain_means": "full_38_has_lower_RMSE",
                    }
                    row.update(
                        paired_group_bootstrap_rmse_difference(
                            temp, f"{target}_obs", "candidate", "reference", "Sample", repeats,
                            SEED + len(rows) * 29,
                        )
                    )
                    rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Computational cost and figures
# -----------------------------------------------------------------------------
def computational_cost_table(prediction_dir: Path, support_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for filename, phase in [
        ("17_sample_group_timings.csv", "sample_group_evaluation"),
        ("26_ref_holdout_timings.csv", "cross_study_evaluation"),
    ]:
        path = prediction_dir / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        numeric = df.select_dtypes(include=[np.number]).columns.tolist()
        time_cols = [c for c in numeric if "time" in c.lower() or "second" in c.lower() or "minute" in c.lower()]
        if not time_cols:
            continue
        for c in time_cols:
            rows.append({"phase": phase, "source_file": filename, "time_column": c, "total": float(df[c].sum()), "unit_as_recorded": c})
    support_log = support_dir / "01_manifest.json"
    if support_log.exists():
        manifest = load_json(support_log)
        for key in ["runtime_seconds", "elapsed_seconds", "total_seconds"]:
            if key in manifest:
                rows.append({"phase": "support_audit", "source_file": "01_manifest.json", "time_column": key, "total": float(manifest[key]), "unit_as_recorded": "seconds"})
    return pd.DataFrame(rows)


def make_figures(
    out_dir: Path,
    primary: pd.DataFrame,
    ablation: pd.DataFrame,
    applicability_class: pd.DataFrame,
    sample_df: pd.DataFrame,
) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    # Main RMSE task comparison.
    plot_df = primary.copy()
    labels = []
    values = []
    for _, r in plot_df.iterrows():
        labels.append(f"{r['validation']}\n{r['head']}\n{r['target']}")
        values.append(r["RMSE"])
    plt.figure(figsize=(12, 5))
    plt.bar(np.arange(len(values)), values)
    plt.xticks(np.arange(len(values)), labels, rotation=45, ha="right")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(fig_dir / "Figure_primary_task_RMSE.png", dpi=220)
    plt.close()

    # Meta-ablation.
    subset = ablation[ablation["analysis_level"] == "cross_fitted_meta_head_on_release_branch_OOF"].copy()
    variants = subset["variant"].drop_duplicates().tolist()
    x = np.arange(len(variants))
    width = 0.25
    plt.figure(figsize=(14, 6))
    for i, target in enumerate(TARGETS):
        vals = [subset.query("variant == @v and target == @target")["RMSE"].iloc[0] for v in variants]
        plt.bar(x + (i - 1) * width, vals, width=width, label=target)
    plt.xticks(x, variants, rotation=40, ha="right")
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "Figure_meta_ablation_RMSE.png", dpi=220)
    plt.close()

    # Support classes, natural sample-group.
    sub = applicability_class.query("validation == 'sample_group' and head == 'natural' and component == 'combined'").copy()
    classes = ["High", "Intermediate", "Low"]
    x = np.arange(len(classes))
    plt.figure(figsize=(9, 5))
    for i, target in enumerate(TARGETS):
        vals = [sub.query("target == @target and applicability_stratum == @c")["RMSE"].iloc[0] for c in classes]
        plt.bar(x + (i - 1) * width, vals, width=width, label=target)
    plt.xticks(x, classes)
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "Figure_applicability_class_RMSE.png", dpi=220)
    plt.close()

    # Observed-predicted and residual panels as separate files per target/head.
    for head in HEADS:
        for target in TARGETS:
            obs = sample_df[f"{target}_obs"].to_numpy(float)
            pred = sample_df[f"{target}_{head}_pred"].to_numpy(float)
            lo = min(obs.min(), pred.min())
            hi = max(obs.max(), pred.max())
            plt.figure(figsize=(5.5, 5.5))
            plt.scatter(obs, pred, s=9, alpha=0.45)
            plt.plot([lo, hi], [lo, hi], linestyle="--")
            plt.xlabel(f"Observed {target}")
            plt.ylabel(f"Predicted {target}")
            plt.tight_layout()
            plt.savefig(fig_dir / f"Observed_predicted_{head}_{target}.png", dpi=220)
            plt.close()

            plt.figure(figsize=(5.5, 4.5))
            plt.scatter(obs, pred - obs, s=9, alpha=0.45)
            plt.axhline(0, linestyle="--")
            plt.xlabel(f"Observed {target}")
            plt.ylabel("Residual (prediction - observation)")
            plt.tight_layout()
            plt.savefig(fig_dir / f"Residual_{head}_{target}.png", dpi=220)
            plt.close()


# -----------------------------------------------------------------------------
# Excel summary
# -----------------------------------------------------------------------------
def format_workbook(path: Path) -> None:
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col_idx, col_cells in enumerate(ws.columns, start=1):
            max_len = 0
            for cell in list(col_cells)[:5000]:
                value = "" if cell.value is None else str(cell.value)
                max_len = max(max_len, len(value))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 11), 42)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"
    wb.save(path)


def write_excel_summary(path: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in tables.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    format_workbook(path)


# -----------------------------------------------------------------------------
# CLI and main
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction-results", type=Path, default=DEFAULT_PREDICTION)
    p.add_argument("--support-results", type=Path, default=DEFAULT_SUPPORT)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model-code", type=Path, default=DEFAULT_MODEL_CODE)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--mode", choices=["fast", "training", "all"], default="all")
    p.add_argument("--analysis-profile", choices=["quick", "balanced", "full"], default="full")
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--direct-chain-trees", type=int, default=None, help="Override ET trees for direct-vs-chain. Default uses selected profile.")
    p.add_argument("--feature-probe-trees", type=int, default=600, help="Representative feature-probe ET trees; 600 is a speed/precision compromise.")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = args.out.expanduser().resolve()
    logger = setup_logger(out_dir)
    start = time.perf_counter()
    logger.info("mode=%s profile=%s", args.mode, args.analysis_profile)
    logger.info("prediction_results=%s", args.prediction_results)
    logger.info("support=%s", args.support_results)
    logger.info("out=%s", out_dir)

    validate_inputs(args.prediction_results, args.support_results, require_support=True)
    model_code = resolve_model_code(args.model_code, Path(__file__).resolve().parent)
    model_mod = import_model_module(model_code)
    profile = model_mod.PROFILES[args.analysis_profile]

    manifest: Dict[str, Any] = {
        "analysis": "Albitron-TPH2O_V1.0_reproducibility",
        "mode": args.mode,
        "analysis_profile": args.analysis_profile,
        "bootstrap_repeats": args.bootstrap_repeats,
        "prediction_results": "results/prediction",
        "support_results": str(args.support_results),
        "data": str(args.data),
        "model_code": str(model_code),
        "model_code_sha256": sha256_file(model_code),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scientific_boundaries": {
            "delta_An_classification": False,
            "pressure_regime_classification": False,
            "post_hoc_pressure_correction": False,
            "global_SHAP": False,
            "feature_causal_interpretation": False,
            "paired_bootstrap_interpretation": "positive gain means candidate has lower RMSE",
        },
    }

    tables: Dict[str, pd.DataFrame] = {}
    sample_df = read_required_csv(args.prediction_results / "10_sample_group_oof_predictions.csv")
    ref_df = read_required_csv(args.prediction_results / "20_ref_holdout_oof_predictions.csv")
    support_sample = read_required_csv(args.support_results / "04_support_oof_sample_group.csv")
    support_ref = read_required_csv(args.support_results / "05_support_oof_complete_ref_holdout.csv")

    if args.mode in {"fast", "all"}:
        logger.info("Run fast OOF analyses")
        primary = primary_bootstrap_table(sample_df, ref_df, args.bootstrap_repeats)
        residual = residual_diagnostics_table(sample_df, ref_df)
        fold_metrics = fold_metrics_table(sample_df, ref_df)
        penalties = deployment_penalty_table(primary)
        meta_metrics, meta_oof, meta_audit = meta_ablation_table(sample_df, model_mod, profile)
        meta_paired = meta_ablation_paired_bootstrap(meta_oof, args.bootstrap_repeats)
        support_rel, applicability_class, support_boot = support_component_analysis(
            support_sample, support_ref, max(100, min(args.bootstrap_repeats, 1000))
        )
        cost = computational_cost_table(args.prediction_results, args.support_results)

        outputs = {
            "01_primary_metrics_bootstrap.csv": primary,
            "02_deployment_and_transfer_penalties.csv": penalties,
            "03_residual_diagnostics.csv": residual,
            "04_fold_level_metrics.csv": fold_metrics,
            "10_meta_ablation_metrics.csv": meta_metrics,
            "11_meta_ablation_oof_predictions.csv": meta_oof,
            "12_meta_ablation_stack_audit.csv": meta_audit,
            "13_support_component_reliability.csv": support_rel,
            "14_support_component_class_metrics.csv": applicability_class,
            "15_support_component_bootstrap.csv": support_boot,
            "16_computational_cost.csv": cost,
            "17_ablation_paired_bootstrap.csv": meta_paired,
        }
        for filename, df in outputs.items():
            df.to_csv(out_dir / filename, index=False, encoding="utf-8-sig")
        tables.update(
            {
                "Primary_metrics": primary,
                "Deployment_penalties": penalties,
                "Meta_ablation": meta_metrics,
                "Support_ablation": support_rel,
                "Applicability_strata": applicability_class,
                "Residual_diagnostics": residual,
                "Fold_metrics": fold_metrics,
                "Computational_cost": cost,
                "Ablation_paired_CI": meta_paired,
            }
        )
        if args.plots:
            make_figures(out_dir, primary, meta_metrics, applicability_class, sample_df)

    if args.mode in {"training", "all"}:
        logger.info("Load calibration data for controlled retraining analyses")
        if not args.data.exists():
            raise FileNotFoundError(args.data)
        raw = model_mod.safe_read(args.data)
        pairs = model_mod.build_pairs(raw)
        chem = model_mod.chemistry_feature_df(pairs, clean_femg=True)

        direct_profile = profile
        if args.direct_chain_trees is not None:
            direct_profile = replace(profile, et_trees=args.direct_chain_trees)
        direct_oof, direct_metrics = run_direct_chain_experiment(
            model_mod, pairs, chem, direct_profile, out_dir, logger, args.resume
        )
        direct_paired = direct_chain_paired_bootstrap(direct_oof, args.bootstrap_repeats)
        direct_paired.to_csv(
            out_dir / "22_direct_vs_chain_paired_bootstrap.csv", index=False, encoding="utf-8-sig"
        )
        tables["Direct_vs_chain"] = direct_metrics
        tables["Direct_chain_paired"] = direct_paired

        probe_profile = replace(profile, et_trees=args.feature_probe_trees)
        feature_map = feature_sets(model_mod, pairs)
        feature_oof, feature_metrics, feature_audit = run_feature_probe(
            model_mod, pairs, feature_map, probe_profile, out_dir, logger, args.resume
        )
        feature_paired = feature_probe_paired_bootstrap(feature_oof, args.bootstrap_repeats)
        feature_paired.to_csv(
            out_dir / "33_feature_probe_paired_bootstrap.csv", index=False, encoding="utf-8-sig"
        )
        tables["Feature_probe"] = feature_metrics
        tables["Feature_numerics"] = feature_audit
        tables["Feature_paired_CI"] = feature_paired
        manifest["direct_chain_profile"] = asdict(direct_profile)
        manifest["feature_probe_profile"] = asdict(probe_profile)
        manifest["feature_probe_scope"] = "representative_direct_ET_not_final_ensemble"

    excel_path = out_dir / "Albitron-TPH2O_V1.0_reproducibility_summary.xlsx"
    if tables:
        write_excel_summary(excel_path, tables)

    elapsed = time.perf_counter() - start
    manifest["elapsed_seconds"] = elapsed
    manifest["outputs"] = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    (out_dir / "99_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Completed in %.1f minutes", elapsed / 60.0)
    logger.info("Summary workbook: %s", excel_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
