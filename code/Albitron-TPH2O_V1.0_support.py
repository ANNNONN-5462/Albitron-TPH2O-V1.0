# -*- coding: utf-8 -*-
# Copyright (c) 2026 Bowei Yang
# SPDX-License-Identifier: MIT
"""
Albitron-TPH2O V1.0 support and applicability workflow.

The support module combines cross-study archive coverage in the released
chemistry feature space with target-specific disagreement among prediction
branches. The resulting strata are empirical applicability descriptors; they
are not probabilities of correctness or confidence intervals.

Author: Bowei Yang
License: MIT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import RobustScaler


# =============================================================================
# Configuration
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTION_RESULTS = REPO_ROOT / "results" / "prediction"
DEFAULT_OUT = REPO_ROOT / "results" / "support"
DEFAULT_FEATURE_ARCHIVE_NAME = "Albitron-TPH2O_V1.0_feature_archive.joblib"
DEFAULT_MODEL_NAME = "Albitron-TPH2O_V1.0_model.joblib"

COL_REF = "Ref"
COL_SAMPLE = "Sample"
TARGETS = ("T", "P", "H2O")
SEED = 42


@dataclass(frozen=True)
class SupportConfig:
    outer_splits: int = 5
    max_pca_components: int = 15
    pca_variance: float = 0.95
    knn_k: int = 10
    nearest_refs: int = 3
    nearest_rows_per_ref: int = 3
    constrained_percentile: float = 75.0
    exploratory_percentile: float = 95.0
    bootstrap_repeats: int = 300


# =============================================================================
# Generic utilities
# =============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def schema_sha256(columns: Sequence[str]) -> str:
    payload = json.dumps(list(columns), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def setup_logging(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("albitron_support_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(out_dir / "00_run.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.asarray(reference, float)
    ref = np.sort(ref[np.isfinite(ref)])
    x = np.asarray(values, float)
    out = np.full(len(x), np.nan, dtype=float)
    good = np.isfinite(x)
    if len(ref) and np.any(good):
        out[good] = 100.0 * np.searchsorted(ref, x[good], side="right") / len(ref)
    return out


def row_iqr(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, float)
    return np.nanquantile(arr, 0.75, axis=1) - np.nanquantile(arr, 0.25, axis=1)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((y[mask] - p[mask]) ** 2)))


def mae(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mask = np.isfinite(y) & np.isfinite(p)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(y[mask] - p[mask])))


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3 or np.nanstd(a[mask]) == 0 or np.nanstd(b[mask]) == 0:
        return float("nan")
    return float(spearmanr(a[mask], b[mask]).statistic)


# =============================================================================
# Versioned feature archive and OOF alignment
# =============================================================================
def load_feature_archive(path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    bundle = joblib.load(path)
    if not isinstance(bundle, dict):
        raise TypeError("Feature archive must be a dictionary bundle")
    if bundle.get("format") != "AlbitronFeatureArchiveV1":
        raise RuntimeError(f"Unsupported feature archive format: {bundle.get('format')!r}")

    row_table = bundle.get("row_table")
    features = bundle.get("chemistry_features")
    columns = list(bundle.get("chemistry_feature_columns", []))
    if not isinstance(row_table, pd.DataFrame) or not isinstance(features, pd.DataFrame):
        raise RuntimeError("Feature archive is missing row_table or chemistry_features")
    if len(row_table) != len(features):
        raise RuntimeError("Stored row table and chemistry feature matrix have different lengths")
    if list(features.columns) != columns:
        raise RuntimeError("Stored chemistry feature columns do not match the stored schema")
    if schema_sha256(columns) != bundle.get("chemistry_feature_schema_sha256"):
        raise RuntimeError("Stored chemistry feature schema hash mismatch")
    for c in (COL_REF, COL_SAMPLE):
        if c not in row_table.columns:
            raise RuntimeError(f"Stored row table is missing {c}")

    rows = row_table.reset_index(drop=True).copy()
    rows[COL_REF] = rows[COL_REF].astype(str).str.strip()
    rows[COL_SAMPLE] = rows[COL_SAMPLE].astype(str).str.strip()
    x = features.reset_index(drop=True).copy()
    return rows, x, bundle


def align_oof(rows: pd.DataFrame, oof: pd.DataFrame) -> pd.DataFrame:
    oof = oof.copy()
    oof[COL_REF] = oof[COL_REF].astype(str).str.strip()
    oof[COL_SAMPLE] = oof[COL_SAMPLE].astype(str).str.strip()

    if len(rows) == len(oof):
        same_ref = rows[COL_REF].to_numpy(str) == oof[COL_REF].to_numpy(str)
        same_sample = rows[COL_SAMPLE].to_numpy(str) == oof[COL_SAMPLE].to_numpy(str)
        if np.all(same_ref & same_sample):
            return oof.reset_index(drop=True)

    left = rows[[COL_REF, COL_SAMPLE]].copy()
    right = oof.copy()
    left["_occ"] = left.groupby([COL_REF, COL_SAMPLE]).cumcount()
    right["_occ"] = right.groupby([COL_REF, COL_SAMPLE]).cumcount()
    right["_oof_order"] = np.arange(len(right))
    merged = left.merge(right, on=[COL_REF, COL_SAMPLE, "_occ"], how="left", validate="one_to_one")
    if merged["_oof_order"].isna().any():
        raise RuntimeError("Could not align OOF predictions to release feature rows")
    return merged.drop(columns=["_occ", "_oof_order"]).reset_index(drop=True)


def branch_spreads(oof: pd.DataFrame, head: str = "natural") -> Dict[str, np.ndarray]:
    spreads: Dict[str, np.ndarray] = {}
    for target in TARGETS:
        prefix = f"{target}_{head}_"
        final_col = f"{target}_{head}_pred"
        cols = [c for c in oof.columns if c.startswith(prefix) and c != final_col]
        if len(cols) < 2:
            raise RuntimeError(f"Need at least two branch predictions for {target}/{head}; found {cols}")
        spreads[target] = row_iqr(oof[cols].to_numpy(float))
    return spreads


# =============================================================================
# Archive geometry
# =============================================================================
def fit_embedding(x_train: pd.DataFrame, config: SupportConfig) -> Tuple[SimpleImputer, RobustScaler, PCA, np.ndarray]:
    imputer = SimpleImputer(strategy="median")
    xi = imputer.fit_transform(x_train)
    scaler = RobustScaler(quantile_range=(10.0, 90.0))
    xs = scaler.fit_transform(xi)

    max_comp = min(config.max_pca_components, xs.shape[1], max(2, xs.shape[0] - 1))
    pca_probe = PCA(n_components=max_comp, random_state=SEED).fit(xs)
    cumulative = np.cumsum(pca_probe.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cumulative, config.pca_variance) + 1)
    n_comp = max(2, min(n_comp, max_comp))
    pca = PCA(n_components=n_comp, random_state=SEED)
    z = pca.fit_transform(xs)
    return imputer, scaler, pca, z


def transform_embedding(x: pd.DataFrame, bundle: Mapping[str, Any]) -> np.ndarray:
    cols = list(bundle["feature_columns"])
    missing = [c for c in cols if c not in x.columns]
    if missing:
        raise KeyError("Query feature table is missing columns: " + ", ".join(missing))
    imputer: SimpleImputer = bundle["imputer"]
    scaler: RobustScaler = bundle["scaler"]
    pca: PCA = bundle["pca"]
    return pca.transform(scaler.transform(imputer.transform(x[cols])))


def distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d2 = np.maximum(aa + bb - 2.0 * a @ b.T, 0.0)
    return np.sqrt(d2)


def eligible_knn_distance(
    z_query: np.ndarray,
    z_train: np.ndarray,
    query_refs: np.ndarray,
    train_refs: np.ndarray,
    query_samples: np.ndarray,
    train_samples: np.ndarray,
    k: int,
    exclude_same_sample: bool,
    exclude_same_ref: bool,
) -> np.ndarray:
    d = distance_matrix(z_query, z_train)
    q_refs = np.asarray(query_refs, object).astype(str)
    t_refs = np.asarray(train_refs, object).astype(str)
    q_samples = np.asarray(query_samples, object).astype(str)
    t_samples = np.asarray(train_samples, object).astype(str)
    out = np.full(len(z_query), np.nan, dtype=float)

    for i in range(len(z_query)):
        allowed = np.ones(len(z_train), dtype=bool)
        if exclude_same_sample:
            allowed &= t_samples != q_samples[i]
        if exclude_same_ref:
            allowed &= t_refs != q_refs[i]
        vals = d[i, allowed]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        take = min(int(k), len(vals))
        out[i] = float(np.median(np.partition(vals, take - 1)[:take]))
    return out


def nearest_reference_table(
    z_query: np.ndarray,
    z_train: np.ndarray,
    train_refs: np.ndarray,
    n_refs: int,
    rows_per_ref: int,
) -> List[List[Tuple[str, float]]]:
    d = distance_matrix(z_query, z_train)
    train_refs = np.asarray(train_refs, object).astype(str)
    unique_refs = np.array(sorted(pd.unique(train_refs)), dtype=object)
    ref_indices = {r: np.where(train_refs == r)[0] for r in unique_refs}
    results: List[List[Tuple[str, float]]] = []

    for i in range(len(z_query)):
        scored: List[Tuple[str, float]] = []
        for ref in unique_refs:
            vals = d[i, ref_indices[ref]]
            vals = vals[np.isfinite(vals)]
            if len(vals) == 0:
                continue
            take = min(int(rows_per_ref), len(vals))
            score = float(np.median(np.partition(vals, take - 1)[:take]))
            scored.append((str(ref), score))
        scored.sort(key=lambda item: item[1])
        results.append(scored[: int(n_refs)])
    return results


# =============================================================================
# Portable support bundle
# =============================================================================
def fit_support_bundle(
    x_train: pd.DataFrame,
    refs: np.ndarray,
    samples: np.ndarray,
    spread_train: Mapping[str, np.ndarray],
    config: SupportConfig,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    imputer, scaler, pca, z = fit_embedding(x_train, config)
    refs = np.asarray(refs, object).astype(str)
    samples = np.asarray(samples, object).astype(str)

    local_ref = eligible_knn_distance(
        z, z, refs, refs, samples, samples,
        k=config.knn_k,
        exclude_same_sample=True,
        exclude_same_ref=False,
    )
    cross_ref = eligible_knn_distance(
        z, z, refs, refs, samples, samples,
        k=config.knn_k,
        exclude_same_sample=True,
        exclude_same_ref=True,
    )

    return {
        "format": "AlbitronArchiveSupportPortableV1",
        "version": "Albitron-TPH2O_V1.0",
        "created_unix": time.time(),
        "feature_columns": list(x_train.columns),
        "feature_schema_sha256": schema_sha256(x_train.columns),
        "imputer": imputer,
        "scaler": scaler,
        "pca": pca,
        "pca_components": int(pca.n_components_),
        "pca_explained_variance_sum": float(np.sum(pca.explained_variance_ratio_)),
        "train_embedding": np.asarray(z, float),
        "train_refs": refs,
        "train_samples": samples,
        "local_distance_reference": np.asarray(local_ref, float),
        "cross_ref_distance_reference": np.asarray(cross_ref, float),
        "spread_reference": {t: np.asarray(spread_train[t], float) for t in TARGETS},
        "config": asdict(config),
        "metadata": dict(metadata or {}),
        "interpretation": {
            "archive_coverage_index": "1 minus the empirical percentile of cross-reference kNN distance",
            "support_index": "geometric mean of cross-reference coverage and target-specific branch stability",
            "applicability_stratum": "empirical qualification class; not probability of correctness",
            "delta_An": "numeric output only; not used in support classification",
            "pressure": "no pressure-regime class and no prediction correction",
        },
    }


def validate_portable_bundle(bundle: Mapping[str, Any]) -> None:
    if bundle.get("format") != "AlbitronArchiveSupportPortableV1":
        raise RuntimeError(f"Unsupported support bundle format: {bundle.get('format')!r}")
    required = [
        "feature_columns", "imputer", "scaler", "pca", "train_embedding",
        "train_refs", "train_samples", "local_distance_reference",
        "cross_ref_distance_reference", "spread_reference", "config",
    ]
    missing = [k for k in required if k not in bundle]
    if missing:
        raise RuntimeError("Support bundle is missing keys: " + ", ".join(missing))
    if schema_sha256(bundle["feature_columns"]) != bundle.get("feature_schema_sha256"):
        raise RuntimeError("Support bundle feature schema hash mismatch")


def apply_support_bundle(
    bundle: Mapping[str, Any],
    x_query: pd.DataFrame,
    refs: Iterable[str],
    samples: Iterable[str],
    spread_query: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    validate_portable_bundle(bundle)
    config = SupportConfig(**dict(bundle["config"]))
    z = transform_embedding(x_query, bundle)
    refs_arr = np.asarray(list(refs), object).astype(str)
    samples_arr = np.asarray(list(samples), object).astype(str)
    if len(refs_arr) != len(z) or len(samples_arr) != len(z):
        raise ValueError("Query refs/samples and feature rows must have the same length")

    local_d = eligible_knn_distance(
        z, np.asarray(bundle["train_embedding"], float),
        refs_arr, np.asarray(bundle["train_refs"], object),
        samples_arr, np.asarray(bundle["train_samples"], object),
        k=config.knn_k,
        exclude_same_sample=True,
        exclude_same_ref=False,
    )
    cross_d = eligible_knn_distance(
        z, np.asarray(bundle["train_embedding"], float),
        refs_arr, np.asarray(bundle["train_refs"], object),
        samples_arr, np.asarray(bundle["train_samples"], object),
        k=config.knn_k,
        exclude_same_sample=True,
        exclude_same_ref=True,
    )
    local_pct = empirical_percentile(local_d, np.asarray(bundle["local_distance_reference"], float))
    cross_pct = empirical_percentile(cross_d, np.asarray(bundle["cross_ref_distance_reference"], float))
    coverage_component = np.clip(1.0 - cross_pct / 100.0, 0.0, 1.0)

    out = pd.DataFrame(
        {
            "local_knn_distance": local_d,
            "local_knn_distance_percentile": local_pct,
            "cross_ref_knn_distance": cross_d,
            "cross_ref_knn_distance_percentile": cross_pct,
            "archive_coverage_index": coverage_component,
        }
    )

    nearest = nearest_reference_table(
        z,
        np.asarray(bundle["train_embedding"], float),
        np.asarray(bundle["train_refs"], object),
        n_refs=config.nearest_refs,
        rows_per_ref=config.nearest_rows_per_ref,
    )
    for rank in range(config.nearest_refs):
        out[f"nearest_ref_{rank + 1}"] = [r[rank][0] if len(r) > rank else "" for r in nearest]
        out[f"nearest_ref_{rank + 1}_distance"] = [r[rank][1] if len(r) > rank else np.nan for r in nearest]

    for target in TARGETS:
        spread = np.asarray(spread_query[target], float)
        if len(spread) != len(out):
            raise ValueError(f"Branch spread length mismatch for {target}")
        spread_pct = empirical_percentile(spread, np.asarray(bundle["spread_reference"][target], float))
        stability_component = np.clip(1.0 - spread_pct / 100.0, 0.0, 1.0)
        support_index = np.sqrt(np.clip(coverage_component * stability_component, 0.0, 1.0))

        cls = np.full(len(out), "Low", dtype=object)
        conditional = (
            (cross_pct <= config.exploratory_percentile)
            & (spread_pct <= config.exploratory_percentile)
        )
        constrained = (
            (cross_pct <= config.constrained_percentile)
            & (spread_pct <= config.constrained_percentile)
        )
        cls[conditional] = "Intermediate"
        cls[constrained] = "High"

        out[f"branch_iqr_{target}"] = spread
        out[f"branch_iqr_percentile_{target}"] = spread_pct
        out[f"model_stability_index_{target}"] = stability_component
        out[f"support_index_{target}"] = support_index
        out[f"applicability_stratum_{target}"] = cls

    return out


# =============================================================================
# Strict OOF support audit
# =============================================================================
def evaluate_validation(
    rows: pd.DataFrame,
    x: pd.DataFrame,
    oof: pd.DataFrame,
    validation: str,
    config: SupportConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    aligned = align_oof(rows, oof)
    spreads = branch_spreads(aligned, head="natural")
    fold_ids = aligned["outer_fold"].to_numpy(int)
    support = pd.DataFrame(index=np.arange(len(rows)))

    for fold in sorted(np.unique(fold_ids)):
        tr = np.where(fold_ids != fold)[0]
        va = np.where(fold_ids == fold)[0]
        logger.info("support OOF %s fold %s | train=%s test=%s", validation, fold, len(tr), len(va))
        bundle = fit_support_bundle(
            x.iloc[tr].reset_index(drop=True),
            rows.iloc[tr][COL_REF].to_numpy(str),
            rows.iloc[tr][COL_SAMPLE].to_numpy(str),
            {t: spreads[t][tr] for t in TARGETS},
            config,
            metadata={"validation": validation, "outer_fold": int(fold)},
        )
        fold_support = apply_support_bundle(
            bundle,
            x.iloc[va].reset_index(drop=True),
            rows.iloc[va][COL_REF].to_numpy(str),
            rows.iloc[va][COL_SAMPLE].to_numpy(str),
            {t: spreads[t][va] for t in TARGETS},
        )
        fold_support.index = va
        for c in fold_support.columns:
            support.loc[va, c] = fold_support[c]
        support.loc[va, "support_pca_components"] = bundle["pca_components"]
        support.loc[va, "support_pca_variance"] = bundle["pca_explained_variance_sum"]

    # Remove any stale support columns if a previously combined audit table was
    # accidentally supplied as the OOF input. The versioned model OOF files do not
    # contain these fields, but this guard prevents duplicate column names.
    aligned_clean = aligned.drop(
        columns=[c for c in support.columns if c in aligned.columns],
        errors="ignore",
    )
    aligned_clean = aligned_clean.loc[:, ~aligned_clean.columns.duplicated()].copy()
    combined = pd.concat(
        [
            rows[[COL_REF, COL_SAMPLE]].reset_index(drop=True),
            aligned_clean.drop(columns=[COL_REF, COL_SAMPLE], errors="ignore").reset_index(drop=True),
            support.reset_index(drop=True),
        ],
        axis=1,
    )
    return combined


# =============================================================================
# Reliability summaries
# =============================================================================
def reliability_tables(
    combined: pd.DataFrame,
    validation: str,
    heads: Sequence[str] = ("archive", "natural"),
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows: List[Dict[str, Any]] = []
    class_rows: List[Dict[str, Any]] = []
    mono_rows: List[Dict[str, Any]] = []
    component_rows: List[Dict[str, Any]] = []
    class_order = ("High", "Intermediate", "Low")

    coverage = combined["archive_coverage_index"].to_numpy(float)
    for head in heads:
        for target in TARGETS:
            y = combined[f"{target}_obs"].to_numpy(float)
            pred = combined[f"{target}_{head}_pred"].to_numpy(float)
            abs_err = np.abs(y - pred)
            support = combined[f"support_index_{target}"].to_numpy(float)
            stability = combined[f"model_stability_index_{target}"].to_numpy(float)

            rho_support = safe_spearman(support, abs_err)
            rho_coverage = safe_spearman(coverage, abs_err)
            rho_stability = safe_spearman(stability, abs_err)

            q25, q75 = np.nanquantile(support, [0.25, 0.75])
            bottom = abs_err[support <= q25]
            top = abs_err[support >= q75]
            ratio = float(np.nanmean(top) / np.nanmean(bottom)) if np.nanmean(bottom) > 0 else np.nan
            summary_rows.append(
                {
                    "validation": validation,
                    "head": head,
                    "target": target,
                    "n": int(np.sum(np.isfinite(abs_err))),
                    "spearman_support_vs_abs_error": rho_support,
                    "top_support_quartile_mae": float(np.nanmean(top)),
                    "bottom_support_quartile_mae": float(np.nanmean(bottom)),
                    "top_to_bottom_mae_ratio": ratio,
                }
            )
            component_rows.extend(
                [
                    {
                        "validation": validation,
                        "head": head,
                        "target": target,
                        "component": "cross_reference_coverage",
                        "spearman_component_vs_abs_error": rho_coverage,
                    },
                    {
                        "validation": validation,
                        "head": head,
                        "target": target,
                        "component": "branch_stability",
                        "spearman_component_vs_abs_error": rho_stability,
                    },
                    {
                        "validation": validation,
                        "head": head,
                        "target": target,
                        "component": "combined_support",
                        "spearman_component_vs_abs_error": rho_support,
                    },
                ]
            )

            class_rmse: Dict[str, float] = {}
            for cls in class_order:
                mask = combined[f"applicability_stratum_{target}"].astype(str).eq(cls).to_numpy()
                n = int(mask.sum())
                r = rmse(y[mask], pred[mask]) if n else np.nan
                m = mae(y[mask], pred[mask]) if n else np.nan
                class_rmse[cls] = r
                class_rows.append(
                    {
                        "validation": validation,
                        "head": head,
                        "target": target,
                        "applicability_stratum": cls,
                        "n": n,
                        "fraction": float(n / len(combined)),
                        "rmse": r,
                        "mae": m,
                        "mean_support_index": float(np.nanmean(support[mask])) if n else np.nan,
                    }
                )

            sequence = [class_rmse[c] for c in class_order if np.isfinite(class_rmse[c])]
            monotonic = all(sequence[i] <= sequence[i + 1] for i in range(len(sequence) - 1))
            mono_rows.append(
                {
                    "validation": validation,
                    "head": head,
                    "target": target,
                    "rmse_high": class_rmse["High"],
                    "rmse_intermediate": class_rmse["Intermediate"],
                    "rmse_low": class_rmse["Low"],
                    "rmse_monotonic": bool(monotonic),
                }
            )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(class_rows),
        pd.DataFrame(mono_rows),
        pd.DataFrame(component_rows),
    )


def grouped_bootstrap_spearman(
    combined: pd.DataFrame,
    validation: str,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    group_col = COL_SAMPLE if validation == "sample_group" else COL_REF
    groups = combined[group_col].astype(str).to_numpy()
    unique_groups = np.array(pd.unique(groups), dtype=object)
    indices = {g: np.where(groups == g)[0] for g in unique_groups}
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    for head in ("archive", "natural"):
        for target in TARGETS:
            y = combined[f"{target}_obs"].to_numpy(float)
            pred = combined[f"{target}_{head}_pred"].to_numpy(float)
            abs_err = np.abs(y - pred)
            support = combined[f"support_index_{target}"].to_numpy(float)
            boot: List[float] = []
            for _ in range(max(20, int(repeats))):
                sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
                idx = np.concatenate([indices[g] for g in sampled])
                rho = safe_spearman(support[idx], abs_err[idx])
                if np.isfinite(rho):
                    boot.append(rho)
            vals = np.asarray(boot, float)
            rows.append(
                {
                    "validation": validation,
                    "head": head,
                    "target": target,
                    "grouping": group_col,
                    "bootstrap_repeats_valid": int(len(vals)),
                    "spearman_point": safe_spearman(support, abs_err),
                    "spearman_bootstrap_median": float(np.nanmedian(vals)) if len(vals) else np.nan,
                    "spearman_ci_2_5": float(np.nanquantile(vals, 0.025)) if len(vals) else np.nan,
                    "spearman_ci_97_5": float(np.nanquantile(vals, 0.975)) if len(vals) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def nearest_reference_recovery(combined: pd.DataFrame, validation: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    exact = []
    for rank in (1, 2, 3):
        hit = combined[f"nearest_ref_{rank}"].astype(str).eq(combined[COL_REF].astype(str)).to_numpy()
        exact.append(hit)
        rows.append(
            {
                "validation": validation,
                "rank": str(rank),
                "exact_ref_hit_rate": float(np.mean(hit)),
            }
        )
    rows.append(
        {
            "validation": validation,
            "rank": "top3_any",
            "exact_ref_hit_rate": float(np.mean(np.column_stack(exact).any(axis=1))),
        }
    )
    return pd.DataFrame(rows)


# =============================================================================
# Main
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Albitron-TPH2O V1.0 support and applicability analysis")
    p.add_argument("--prediction-results", type=Path, default=DEFAULT_PREDICTION_RESULTS)
    p.add_argument(
        "--feature-archive",
        type=Path,
        default=None,
        help="Defaults to <prediction-results>/Albitron-TPH2O_V1.0_feature_archive.joblib",
    )
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--allow-alternate-profile", action="store_true", help="Allow support analysis of prediction results produced with a non-full profile")
    p.add_argument("--skip-ref-holdout", action="store_true")
    p.add_argument("--knn-k", type=int, default=10)
    p.add_argument("--bootstrap-repeats", type=int, default=300)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    prediction_dir = args.prediction_results.expanduser().resolve()
    feature_path = (
        args.feature_archive.expanduser().resolve()
        if args.feature_archive is not None
        else prediction_dir / DEFAULT_FEATURE_ARCHIVE_NAME
    )
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(out_dir)
    started = time.time()

    manifest_path = prediction_dir / "01_manifest.json"
    sample_oof_path = prediction_dir / "10_sample_group_oof_predictions.csv"
    ref_oof_path = prediction_dir / "20_ref_holdout_oof_predictions.csv"
    required = [manifest_path, sample_oof_path, feature_path]
    if not args.skip_ref_holdout:
        required.append(ref_oof_path)
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = manifest.get("profile", {})
    profile_name = str(profile.get("name", "")) if isinstance(profile, dict) else str(profile)
    if profile_name != "full" and not args.allow_alternate_profile:
        raise RuntimeError(
            f"Prediction profile is {profile_name!r}, not 'full'. "
            "Use the full release results or pass --allow-alternate-profile explicitly."
        )

    config = SupportConfig(
        knn_k=max(2, int(args.knn_k)),
        bootstrap_repeats=max(20, int(args.bootstrap_repeats)),
    )
    rows, x, feature_archive = load_feature_archive(feature_path)
    if manifest.get("data_sha256") and feature_archive.get("source_data_sha256"):
        if manifest["data_sha256"] != feature_archive["source_data_sha256"]:
            raise RuntimeError("Prediction manifest and feature archive use different source databases")

    logger.info("Albitron-TPH2O V1.0 support analysis started")
    logger.info("prediction_results=%s", prediction_dir)
    logger.info("feature_archive=%s", feature_path)
    logger.info("profile=%s", profile_name)
    logger.info("rows=%s refs=%s samples=%s features=%s", len(rows), rows[COL_REF].nunique(), rows[COL_SAMPLE].nunique(), x.shape[1])
    logger.info("out=%s", out_dir)

    sample_oof = align_oof(rows, pd.read_csv(sample_oof_path))
    ref_oof = None
    if not args.skip_ref_holdout:
        ref_oof = align_oof(rows, pd.read_csv(ref_oof_path))

    sample_combined = evaluate_validation(rows, x, sample_oof, "sample_group", config, logger)
    ref_combined = None
    if ref_oof is not None:
        ref_combined = evaluate_validation(rows, x, ref_oof, "complete_ref_holdout", config, logger)

    summary_parts: List[pd.DataFrame] = []
    class_parts: List[pd.DataFrame] = []
    mono_parts: List[pd.DataFrame] = []
    component_parts: List[pd.DataFrame] = []
    bootstrap_parts: List[pd.DataFrame] = []
    nearest_parts: List[pd.DataFrame] = []

    for validation, combined in [("sample_group", sample_combined), ("complete_ref_holdout", ref_combined)]:
        if combined is None:
            continue
        summary, classes, mono, components = reliability_tables(combined, validation)
        summary_parts.append(summary)
        class_parts.append(classes)
        mono_parts.append(mono)
        component_parts.append(components)
        bootstrap_parts.append(
            grouped_bootstrap_spearman(
                combined,
                validation=validation,
                repeats=config.bootstrap_repeats,
                seed=SEED + (0 if validation == "sample_group" else 10000),
            )
        )
        nearest_parts.append(nearest_reference_recovery(combined, validation))

    reliability_summary = pd.concat(summary_parts, ignore_index=True)
    class_metrics = pd.concat(class_parts, ignore_index=True)
    monotonicity = pd.concat(mono_parts, ignore_index=True)
    component_reliability = pd.concat(component_parts, ignore_index=True)
    bootstrap_ci = pd.concat(bootstrap_parts, ignore_index=True)
    nearest_recovery = pd.concat(nearest_parts, ignore_index=True)

    # Fit and save the final full-archive portable bundle.
    sample_spreads = branch_spreads(sample_oof, head="natural")
    model_path = prediction_dir / DEFAULT_MODEL_NAME
    final_bundle = fit_support_bundle(
        x,
        rows[COL_REF].to_numpy(str),
        rows[COL_SAMPLE].to_numpy(str),
        sample_spreads,
        config,
        metadata={
            "prediction_results_directory": "results/prediction",
            "prediction_profile": profile_name,
            "prediction_manifest_sha256": sha256_file(manifest_path),
            "feature_archive_file": feature_path.name,
            "feature_archive_sha256": sha256_file(feature_path),
            "prediction_model_file": model_path.name if model_path.exists() else None,
            "prediction_model_sha256": sha256_file(model_path) if model_path.exists() else None,
            "source_data_sha256": feature_archive.get("source_data_sha256"),
        },
    )
    bundle_path = out_dir / "Albitron-TPH2O_V1.0_support.joblib"
    joblib.dump(final_bundle, bundle_path, compress=3)

    # Independent reload check.
    reloaded = joblib.load(bundle_path)
    validate_portable_bundle(reloaded)
    n_smoke = min(16, len(rows))
    smoke = apply_support_bundle(
        reloaded,
        x.iloc[:n_smoke].reset_index(drop=True),
        rows.iloc[:n_smoke][COL_REF].to_numpy(str),
        rows.iloc[:n_smoke][COL_SAMPLE].to_numpy(str),
        {t: sample_spreads[t][:n_smoke] for t in TARGETS},
    )
    if not np.isfinite(smoke[["local_knn_distance", "cross_ref_knn_distance"]].to_numpy(float)).all():
        raise RuntimeError("Portable support bundle check produced non-finite distances")

    # Table 1: primary prediction information. Delta-An remains numeric only.
    table1_cols = [
        COL_REF, COL_SAMPLE, "outer_fold",
        "T_obs", "T_archive_pred", "T_natural_pred",
        "P_obs", "P_archive_pred", "P_natural_pred",
        "H2O_obs", "H2O_archive_pred", "H2O_natural_pred",
        "An_obs_molpct", "delta_An_strict",
    ]
    table1 = sample_combined[[c for c in table1_cols if c in sample_combined.columns]].copy()

    # Table 2: support analysis only. No domain and no pressure-regime fields.
    table2_cols = [
        COL_REF, COL_SAMPLE, "outer_fold",
        "local_knn_distance", "local_knn_distance_percentile",
        "cross_ref_knn_distance", "cross_ref_knn_distance_percentile",
        "archive_coverage_index",
        "nearest_ref_1", "nearest_ref_1_distance",
        "nearest_ref_2", "nearest_ref_2_distance",
        "nearest_ref_3", "nearest_ref_3_distance",
    ]
    for target in TARGETS:
        table2_cols.extend(
            [
                f"branch_iqr_{target}",
                f"branch_iqr_percentile_{target}",
                f"model_stability_index_{target}",
                f"support_index_{target}",
                f"applicability_stratum_{target}",
            ]
        )
    table2 = sample_combined[[c for c in table2_cols if c in sample_combined.columns]].copy()

    # Persist outputs.
    sample_combined.to_csv(out_dir / "04_support_oof_sample_group.csv", index=False, encoding="utf-8-sig")
    if ref_combined is not None:
        ref_combined.to_csv(out_dir / "05_support_oof_complete_ref_holdout.csv", index=False, encoding="utf-8-sig")
    reliability_summary.to_csv(out_dir / "06_support_reliability_summary.csv", index=False, encoding="utf-8-sig")
    class_metrics.to_csv(out_dir / "07_applicability_class_metrics.csv", index=False, encoding="utf-8-sig")
    monotonicity.to_csv(out_dir / "08_support_monotonicity.csv", index=False, encoding="utf-8-sig")
    component_reliability.to_csv(out_dir / "09_component_reliability.csv", index=False, encoding="utf-8-sig")
    bootstrap_ci.to_csv(out_dir / "10_group_bootstrap_spearman.csv", index=False, encoding="utf-8-sig")
    nearest_recovery.to_csv(out_dir / "11_nearest_reference_recovery.csv", index=False, encoding="utf-8-sig")
    smoke.to_csv(out_dir / "12_portable_bundle_smoke_test.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"feature": x.columns}).to_csv(out_dir / "13_feature_schema.csv", index=False, encoding="utf-8-sig")
    table1.to_csv(out_dir / "Table_1_prediction_information.csv", index=False, encoding="utf-8-sig")
    table2.to_csv(out_dir / "Table_2_support_audit.csv", index=False, encoding="utf-8-sig")

    judgment = reliability_summary.merge(monotonicity, on=["validation", "head", "target"], how="left")
    judgment = judgment.merge(
        bootstrap_ci[["validation", "head", "target", "spearman_ci_2_5", "spearman_ci_97_5"]],
        on=["validation", "head", "target"],
        how="left",
    )
    judgment["support_orders_error"] = judgment["spearman_support_vs_abs_error"] < 0
    judgment["bootstrap_ci_below_zero"] = judgment["spearman_ci_97_5"] < 0
    judgment.to_csv(out_dir / "14_reliability_judgment.csv", index=False, encoding="utf-8-sig")

    try:
        with pd.ExcelWriter(out_dir / "Albitron-TPH2O_V1.0_support_results.xlsx", engine="openpyxl") as writer:
            table1.to_excel(writer, sheet_name="Table1_predictions", index=False)
            table2.to_excel(writer, sheet_name="Table2_support", index=False)
            reliability_summary.to_excel(writer, sheet_name="Reliability", index=False)
            class_metrics.to_excel(writer, sheet_name="Class_metrics", index=False)
            monotonicity.to_excel(writer, sheet_name="Monotonicity", index=False)
            component_reliability.to_excel(writer, sheet_name="Components", index=False)
            bootstrap_ci.to_excel(writer, sheet_name="Bootstrap_CI", index=False)
            nearest_recovery.to_excel(writer, sheet_name="Nearest_refs", index=False)
    except ImportError:
        logger.warning("openpyxl is unavailable; Excel workbook was not written")

    import sklearn
    manifest_out = {
        "created_unix": time.time(),
        "elapsed_seconds": time.time() - started,
        "prediction_results_directory": "results/prediction",
        "prediction_profile": profile_name,
        "prediction_manifest_sha256": sha256_file(manifest_path),
        "feature_archive_file": feature_path.name,
        "feature_archive_sha256": sha256_file(feature_path),
        "feature_archive_format": feature_archive.get("format"),
        "source_data_sha256": feature_archive.get("source_data_sha256"),
        "feature_schema_sha256": schema_sha256(x.columns),
        "prediction_model_file": model_path.name if model_path.exists() else None,
        "prediction_model_sha256": sha256_file(model_path) if model_path.exists() else None,
        "support_bundle_path": str(bundle_path),
        "support_bundle_sha256": sha256_file(bundle_path),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "support_config": asdict(config),
        "n_rows": int(len(rows)),
        "n_refs": int(rows[COL_REF].nunique()),
        "n_samples": int(rows[COL_SAMPLE].nunique()),
        "feature_count": int(x.shape[1]),
        "pca_components": int(final_bundle["pca_components"]),
        "pca_explained_variance_sum": float(final_bundle["pca_explained_variance_sum"]),
        "design": {
            "domain_component": False,
            "cross_reference_coverage": True,
            "target_specific_branch_disagreement": True,
            "delta_An_classification": False,
            "pressure_regime_classification": False,
            "prediction_correction": False,
        },
    }
    (out_dir / "01_manifest.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    logger.info("completed in %.2f minutes", (time.time() - started) / 60.0)
    logger.info("portable bundle=%s", bundle_path)
    logger.info("Table 1=%s", out_dir / "Table_1_prediction_information.csv")
    logger.info("Table 2=%s", out_dir / "Table_2_support_audit.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
