# -*- coding: utf-8 -*-
# Copyright (c) 2026 Bowei Yang
# SPDX-License-Identifier: MIT
"""
Albitron-TPH2O V1.0 prediction, validation, and model-export workflow.

This script reconstructs the paired plagioclase-liquid feature space, evaluates
sequential T -> P -> H2O ensembles with grouped cross-validation, evaluates
transfer to held-out studies, computes the independent delta-An diagnostic, and
exports the trained prediction and feature-archive bundles used by the release.

Default repository layout
-------------------------
Input data:   ../data/Table_SS1_calibration_database.csv
Output:       ../results/prediction/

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
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

try:
    from sklearn.preprocessing import OneHotEncoder
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scikit-learn is required") from exc

try:
    from catboost import CatBoostRegressor
except Exception as exc:  # pragma: no cover
    CatBoostRegressor = None
    CATBOOST_IMPORT_ERROR = exc
else:
    CATBOOST_IMPORT_ERROR = None


# =============================================================================
# Defaults and configuration
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = REPO_ROOT / "data" / "Table_SS1_calibration_database.csv"
DEFAULT_OUT = REPO_ROOT / "results" / "prediction"

OX = ["SiO2", "TiO2", "Al2O3", "FeOt", "MgO", "CaO", "Na2O", "K2O"]
Y_COLS = ["P_MPa", "T_C", "H2O_wt"]
COL_REF = "Ref"
COL_SAMPLE = "Sample"
TOTAL_LIQ_COL = "Glassraw_Total"
TOTAL_PLAG_COL = "Plag_Total"
EXCLUDE_REGEX = r"(?:oxide|haematite|hematite)"
P_BOUND = 500.0
SEED = 42
UNKNOWN_REF = "__ZERO__"
TARGETS = ("T", "P", "H2O")
TARGET_COLUMN = {"T": "T_C", "P": "P_MPa", "H2O": "H2O_wt"}
TARGET_TOL = {"T": 25.0, "P": 60.0, "H2O": 0.65}
CUTLER_INDEPENDENT = {"T": 38.0, "P": 91.0, "H2O": 0.97}

@dataclass(frozen=True)
class Profile:
    name: str
    outer_splits: int
    inner_splits: int
    hgb_t_iter: int
    hgb_p_iter: int
    hgb_h_iter: int
    et_trees: int
    cat_iterations: int
    eq_trees: int
    cat_depth: int
    threads: int
    stack_alpha: float
    max_blend_branches: int
    min_blend_gain: float
    cat_rsm: float
    cat_subsample: float


PROFILES: Dict[str, Profile] = {
    "quick": Profile(
        name="quick",
        outer_splits=3,
        inner_splits=3,
        hgb_t_iter=80,
        hgb_p_iter=80,
        hgb_h_iter=80,
        et_trees=100,
        cat_iterations=100,
        eq_trees=120,
        cat_depth=5,
        threads=4,
        stack_alpha=1e-3,
        max_blend_branches=3,
        min_blend_gain=0.001,
        cat_rsm=0.85,
        cat_subsample=0.85,
    ),
    "balanced": Profile(
        name="balanced",
        outer_splits=5,
        inner_splits=4,
        hgb_t_iter=350,
        hgb_p_iter=350,
        hgb_h_iter=320,
        et_trees=500,
        cat_iterations=280,
        eq_trees=500,
        cat_depth=6,
        threads=max(1, min(12, os.cpu_count() or 4)),
        stack_alpha=2e-3,
        max_blend_branches=4,
        min_blend_gain=0.0015,
        cat_rsm=0.85,
        cat_subsample=0.85,
    ),
    "full": Profile(
        name="full",
        outer_splits=5,
        inner_splits=5,
        hgb_t_iter=800,
        hgb_p_iter=700,
        hgb_h_iter=650,
        et_trees=1200,
        cat_iterations=550,
        eq_trees=1000,
        cat_depth=6,
        threads=max(1, min(12, os.cpu_count() or 4)),
        stack_alpha=2e-3,
        max_blend_branches=4,
        min_blend_gain=0.0015,
        cat_rsm=0.90,
        cat_subsample=0.90,
    ),
}


@dataclass(frozen=True)
class BranchSpec:
    name: str
    family: str  # hgb, et, cat
    use_ref: bool
    ref_dropout: float = 0.0


AVAILABLE_BRANCHES: Tuple[BranchSpec, ...] = (
    BranchSpec("hgb_ref", "hgb", True, 0.0),
    BranchSpec("et_ref", "et", True, 0.0),
    BranchSpec("hgb_chem", "hgb", False, 0.0),
    BranchSpec("et_chem", "et", False, 0.0),
    BranchSpec("cat_ref", "cat", True, 0.0),
    BranchSpec("cat_drop20", "cat", True, 0.20),
    BranchSpec("cat_drop40", "cat", True, 0.40),
)

# Default release preset omits the 20% study-label-dropout CatBoost branch;
# it remains available through --branch-preset all or --branches.
DEFAULT_BRANCHES: Tuple[BranchSpec, ...] = tuple(
    b for b in AVAILABLE_BRANCHES if b.name != "cat_drop20"
)

BRANCH_PRESETS: Dict[str, Tuple[BranchSpec, ...]] = {
    "optimized": DEFAULT_BRANCHES,
    "all": AVAILABLE_BRANCHES,
    "fast": tuple(
        b for b in AVAILABLE_BRANCHES
        if b.name in {"hgb_ref", "et_ref", "hgb_chem", "et_chem", "cat_drop40"}
    ),
    "tree_only": tuple(
        b for b in AVAILABLE_BRANCHES
        if b.name in {"hgb_ref", "et_ref", "hgb_chem", "et_chem"}
    ),
}

CAT_DEVICE_MODE = "cpu"


# =============================================================================
# Generic utilities
# =============================================================================
def setup_logger(out_dir: Path) -> logging.Logger:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("albitron_v1")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    fh = logging.FileHandler(out_dir / "00_run.log", mode="w", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    last: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception as exc:
            last = exc
    raise RuntimeError(f"Cannot read {path}: {last}")


def rmse(y: Sequence[float], p: Sequence[float]) -> float:
    return float(np.sqrt(mean_squared_error(np.asarray(y, float), np.asarray(p, float))))


def metric_row(y: np.ndarray, p: np.ndarray, target: str, **extra: Any) -> Dict[str, Any]:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    mask = np.isfinite(y) & np.isfinite(p)
    row: Dict[str, Any] = dict(extra)
    row.update(
        {
            "target": target,
            "n": int(mask.sum()),
            "RMSE": rmse(y[mask], p[mask]),
            "MAE": float(mean_absolute_error(y[mask], p[mask])),
            "R2": float(r2_score(y[mask], p[mask])),
            "MBE": float(np.mean(p[mask] - y[mask])),
            "within_tolerance_pct": float(
                100.0 * np.mean(np.abs(p[mask] - y[mask]) <= TARGET_TOL[target])
            ),
        }
    )
    return row


def _norm_colname(s: str) -> str:
    s = str(s).strip().replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", "", s).lower()


def canonicalize_columns(df: pd.DataFrame, required: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {
        "P（Mpa）": "P_MPa",
        "P(Mpa)": "P_MPa",
        "P_Mpa": "P_MPa",
        "T（℃）": "T_C",
        "T(C)": "T_C",
        "T_Celsius": "T_C",
        "H2O（wt%）": "H2O_wt",
        "H2O(wt%)": "H2O_wt",
        "H2O_wt%": "H2O_wt",
        "Glassraw.Total": "Glassraw_Total",
        "Glassraw Total": "Glassraw_Total",
        "Plag.Total": "Plag_Total",
        "Plag Total": "Plag_Total",
    }
    df = df.rename(columns={c: aliases.get(c, c) for c in df.columns})
    norm2orig: Dict[str, str] = {}
    for c in df.columns:
        norm2orig.setdefault(_norm_colname(c).replace(".", "_"), c)
    rename: Dict[str, str] = {}
    missing: List[str] = []
    for canon in required:
        key = _norm_colname(canon).replace(".", "_")
        if key in norm2orig:
            rename[norm2orig[key]] = canon
        else:
            missing.append(canon)
    if missing:
        raise KeyError("Missing required columns: " + ", ".join(missing))
    return df.rename(columns=rename)


def closure_100(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(arr, float)
    x = np.where(np.isfinite(x), x, np.nan)
    x = np.maximum(x, eps)
    s = np.nansum(x, axis=1, keepdims=True)
    return 100.0 * x / s


def clr_transform(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = closure_100(arr, eps)
    lx = np.log(x)
    return lx - np.nanmean(lx, axis=1, keepdims=True)


def stable_ratio(a: Sequence[float], b: Sequence[float], floor: float = 0.02) -> np.ndarray:
    """Numerically stable ratio. Values below the floor are treated as missing."""
    aa = np.asarray(a, float)
    bb = np.asarray(b, float)
    out = np.full_like(aa, np.nan, dtype=float)
    mask = np.isfinite(aa) & np.isfinite(bb) & (np.abs(bb) >= float(floor))
    out[mask] = aa[mask] / bb[mask]
    return out


def an_ab_or_from_oxides(CaO: Sequence[float], Na2O: Sequence[float], K2O: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mw = {"CaO": 56.077, "Na2O": 61.979, "K2O": 94.196}
    ca = np.asarray(CaO, float) / mw["CaO"]
    na = 2.0 * np.asarray(Na2O, float) / mw["Na2O"]
    kk = 2.0 * np.asarray(K2O, float) / mw["K2O"]
    total = ca + na + kk
    an = np.where(total > 0, ca / total, np.nan)
    ab = np.where(total > 0, na / total, np.nan)
    orr = np.where(total > 0, kk / total, np.nan)
    return an, ab, orr


def make_group_splits(groups: np.ndarray, n_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups).astype(str)
    n_unique = len(np.unique(groups))
    k = min(int(n_splits), n_unique)
    if k < 2:
        raise ValueError("At least two unique groups are required")
    dummy = np.zeros(len(groups))
    return list(GroupKFold(k).split(dummy, groups=groups))


def fold_id_from_splits(n: int, splits: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    fold_id = np.full(n, -1, dtype=int)
    for i, (_, va) in enumerate(splits):
        fold_id[np.asarray(va, int)] = i
    if np.any(fold_id < 0):
        raise RuntimeError("Incomplete fold assignment")
    return fold_id


# =============================================================================
# Dataset and features
# =============================================================================
def build_pairs(df_raw: pd.DataFrame, p_bound: float = P_BOUND) -> pd.DataFrame:
    required = (
        [COL_REF, COL_SAMPLE]
        + [f"{c}_liq" for c in OX]
        + [TOTAL_LIQ_COL]
        + [f"{c}_plag" for c in OX]
        + [TOTAL_PLAG_COL]
        + Y_COLS
    )
    df = canonicalize_columns(df_raw, required)
    df[COL_REF] = df[COL_REF].astype(str).str.strip()
    df[COL_SAMPLE] = df[COL_SAMPLE].astype(str).str.strip()
    bad = df[COL_SAMPLE].str.contains(EXCLUDE_REGEX, case=False, na=False, regex=True)
    df = df.loc[~bad].copy()

    numeric = (
        [f"{c}_liq" for c in OX]
        + [TOTAL_LIQ_COL]
        + [f"{c}_plag" for c in OX]
        + [TOTAL_PLAG_COL]
        + Y_COLS
    )
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["total_liq"] = df[TOTAL_LIQ_COL].astype(float)
    df["deficit_liq"] = 100.0 - df["total_liq"]
    df["total_plag"] = df[TOTAL_PLAG_COL].astype(float)
    df["deficit_plag"] = 100.0 - df["total_plag"]

    df = df.dropna(subset=["SiO2_liq"] + Y_COLS).copy()
    df = df.loc[df["P_MPa"] <= float(p_bound)].copy()
    finite_y = np.isfinite(df[Y_COLS].to_numpy(float)).all(axis=1)
    df = df.loc[finite_y].reset_index(drop=True)

    an_p, _, _ = an_ab_or_from_oxides(df["CaO_plag"], df["Na2O_plag"], df["K2O_plag"])
    df["An_obs_molpct"] = 100.0 * an_p
    if df.empty:
        raise ValueError("Dataset empty after screening")
    return df


def chemistry_feature_df(pairs: pd.DataFrame, clean_femg: bool = True) -> pd.DataFrame:
    x_liq = pairs[[f"{c}_liq" for c in OX]].to_numpy(float)
    x_plag = pairs[[f"{c}_plag" for c in OX]].to_numpy(float)
    clr_l = clr_transform(x_liq)
    clr_p = clr_transform(x_plag)
    clr_d = clr_l - clr_p

    an_l, ab_l, or_l = an_ab_or_from_oxides(pairs["CaO_liq"], pairs["Na2O_liq"], pairs["K2O_liq"])

    ratio_l_alsi = stable_ratio(pairs["Al2O3_liq"], pairs["SiO2_liq"], floor=0.05)
    ratio_l_femg = stable_ratio(pairs["FeOt_liq"], pairs["MgO_liq"], floor=0.02)
    ratio_l_alkca = stable_ratio(pairs["Na2O_liq"] + pairs["K2O_liq"], pairs["CaO_liq"], floor=0.02)
    ratio_p_alsi = stable_ratio(pairs["Al2O3_plag"], pairs["SiO2_plag"], floor=0.05)
    ratio_p_femg = stable_ratio(pairs["FeOt_plag"], pairs["MgO_plag"], floor=0.02)
    ratio_p_alkca = stable_ratio(pairs["Na2O_plag"] + pairs["K2O_plag"], pairs["CaO_plag"], floor=0.02)

    cols: Dict[str, np.ndarray] = {}
    for i, ox in enumerate(OX):
        cols[f"clr_liq_{ox}"] = clr_l[:, i]
        cols[f"clr_plag_{ox}"] = clr_p[:, i]
        cols[f"clr_d_{ox}"] = clr_d[:, i]

    cols.update(
        {
            "anL": an_l,
            "abL": ab_l,
            "orL": or_l,
            "ratioL_AlSi": ratio_l_alsi,
            "ratioL_AlkCa": ratio_l_alkca,
            "ratioP_AlSi": ratio_p_alsi,
            "ratioP_AlkCa": ratio_p_alkca,
            "ratioD_AlSi": ratio_l_alsi - ratio_p_alsi,
            "ratioD_AlkCa": ratio_l_alkca - ratio_p_alkca,
            "total_liq": pairs["total_liq"].to_numpy(float),
            "deficit_liq": pairs["deficit_liq"].to_numpy(float),
            "total_plag": pairs["total_plag"].to_numpy(float),
            "deficit_plag": pairs["deficit_plag"].to_numpy(float),
            "An_obs_molpct": pairs["An_obs_molpct"].to_numpy(float),
        }
    )
    if not clean_femg:
        cols.update(
            {
                "ratioL_FeMg": ratio_l_femg,
                "ratioP_FeMg": ratio_p_femg,
                "ratioD_FeMg": ratio_l_femg - ratio_p_femg,
            }
        )

    out = pd.DataFrame(cols)
    return out.replace([np.inf, -np.inf], np.nan)


def eq_feature_df(pairs: pd.DataFrame) -> pd.DataFrame:
    x_liq = pairs[[f"{c}_liq" for c in OX]].to_numpy(float)
    clr_l = clr_transform(x_liq)
    an_l, ab_l, or_l = an_ab_or_from_oxides(pairs["CaO_liq"], pairs["Na2O_liq"], pairs["K2O_liq"])
    cols: Dict[str, np.ndarray] = {}
    for i, ox in enumerate(OX):
        cols[f"clr_liq_{ox}"] = clr_l[:, i]
    cols.update(
        {
            "anL": an_l,
            "abL": ab_l,
            "orL": or_l,
            "ratioL_AlSi": stable_ratio(pairs["Al2O3_liq"], pairs["SiO2_liq"], 0.05),
            "ratioL_AlkCa": stable_ratio(pairs["Na2O_liq"] + pairs["K2O_liq"], pairs["CaO_liq"], 0.02),
            "total_liq": pairs["total_liq"].to_numpy(float),
            "deficit_liq": pairs["deficit_liq"].to_numpy(float),
        }
    )
    return pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan)


def feature_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for c in df.columns:
        x = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        finite = x[np.isfinite(x)]
        rows.append(
            {
                "feature": c,
                "n": len(x),
                "missing": int(np.sum(~np.isfinite(x))),
                "missing_pct": float(100 * np.mean(~np.isfinite(x))),
                "min": float(np.min(finite)) if len(finite) else np.nan,
                "p01": float(np.quantile(finite, 0.01)) if len(finite) else np.nan,
                "median": float(np.median(finite)) if len(finite) else np.nan,
                "p99": float(np.quantile(finite, 0.99)) if len(finite) else np.nan,
                "max": float(np.max(finite)) if len(finite) else np.nan,
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# Encoders and stage models
# =============================================================================
def make_onehot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:  # older scikit-learn
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


@dataclass
class NumericRefEncoder:
    use_ref: bool
    imputer: SimpleImputer = field(default_factory=lambda: SimpleImputer(strategy="median"))
    ref_encoder: Optional[OneHotEncoder] = None
    columns: List[str] = field(default_factory=list)

    def fit(self, x: pd.DataFrame, refs: pd.Series) -> "NumericRefEncoder":
        self.columns = list(x.columns)
        self.imputer.fit(x[self.columns])
        if self.use_ref:
            self.ref_encoder = make_onehot_encoder()
            self.ref_encoder.fit(np.asarray(refs.astype(str)).reshape(-1, 1))
        return self

    def transform(self, x: pd.DataFrame, refs: pd.Series, zero_ref: bool = False) -> np.ndarray:
        numeric = self.imputer.transform(x[self.columns]).astype(np.float32)
        if not self.use_ref:
            return numeric
        if self.ref_encoder is None:
            raise RuntimeError("Ref encoder not fitted")
        values = np.full(len(x), UNKNOWN_REF, dtype=object) if zero_ref else refs.astype(str).to_numpy(object)
        onehot = self.ref_encoder.transform(values.reshape(-1, 1)).astype(np.float32)
        return np.hstack([numeric, onehot])


class ETMedianModel:
    def __init__(self, model: ExtraTreesRegressor):
        self.model = model

    def predict(self, x: np.ndarray) -> np.ndarray:
        all_p = np.stack([tree.predict(x) for tree in self.model.estimators_], axis=0)
        return np.median(all_p, axis=0)

    def predict_std(self, x: np.ndarray) -> np.ndarray:
        all_p = np.stack([tree.predict(x) for tree in self.model.estimators_], axis=0)
        return np.std(all_p, axis=0, ddof=1)


@dataclass
class FittedStageModel:
    spec: BranchSpec
    target: str
    encoder: Optional[NumericRefEncoder]
    model: Any
    feature_columns: List[str]
    h2o_hi: Optional[float] = None

    def predict(self, x: pd.DataFrame, refs: pd.Series, zero_ref: bool) -> np.ndarray:
        if self.spec.family in {"hgb", "et"}:
            if self.encoder is None:
                raise RuntimeError("Missing numeric encoder")
            xx = self.encoder.transform(x, refs, zero_ref=zero_ref)
            pred = self.model.predict(xx)
        elif self.spec.family == "cat":
            xx = x.copy()
            if self.spec.use_ref:
                xx["RefCat"] = UNKNOWN_REF if zero_ref else refs.astype(str).to_numpy()
            pred = self.model.predict(xx)
        else:  # pragma: no cover
            raise ValueError(self.spec.family)
        pred = np.asarray(pred, float)
        if self.target == "H2O":
            pred = np.clip(pred, 0.0, self.h2o_hi if self.h2o_hi is not None else np.inf)
        return pred


def make_stage_estimator(spec: BranchSpec, target: str, profile: Profile, seed: int) -> Any:
    if spec.family == "hgb":
        max_iter = {"T": profile.hgb_t_iter, "P": profile.hgb_p_iter, "H2O": profile.hgb_h_iter}[target]
        depth = {"T": 8, "P": 7, "H2O": 7}[target]
        lr = {"T": 0.035, "P": 0.04, "H2O": 0.04}[target]
        return HistGradientBoostingRegressor(
            random_state=seed,
            max_depth=depth,
            learning_rate=lr,
            max_iter=max_iter,
            l2_regularization=0.1,
            early_stopping=False,
        )
    if spec.family == "et":
        return ExtraTreesRegressor(
            n_estimators=profile.et_trees,
            random_state=seed,
            n_jobs=profile.threads,
            max_features="sqrt",
            min_samples_leaf=1,
            bootstrap=False,
        )
    if spec.family == "cat":
        if CatBoostRegressor is None:
            raise RuntimeError(
                "CatBoost is required for the default V1.0 branches. Install with 'pip install catboost'. "
                f"Original import error: {CATBOOST_IMPORT_ERROR}"
            )
        params: Dict[str, Any] = dict(
            iterations=profile.cat_iterations,
            depth=profile.cat_depth,
            learning_rate=0.04,
            loss_function="RMSE",
            random_seed=seed,
            l2_leaf_reg=5.0,
            random_strength=0.30,
            border_count=64,
            verbose=False,
            allow_writing_files=False,
            thread_count=profile.threads,
            boosting_type="Plain",
            bootstrap_type="Bernoulli",
            subsample=profile.cat_subsample,
            leaf_estimation_iterations=1,
        )
        if CAT_DEVICE_MODE == "gpu":
            params.update(task_type="GPU", devices="0")
            # GPU CatBoost uses a different numerical path. It is faster but
            # should be reported separately from CPU manuscript runs.
            params["border_count"] = 64
        else:
            params["rsm"] = profile.cat_rsm
        return CatBoostRegressor(**params)
    raise ValueError(spec.family)


def fit_stage_model(
    spec: BranchSpec,
    target: str,
    x_train: pd.DataFrame,
    refs_train: pd.Series,
    y_train: np.ndarray,
    profile: Profile,
    seed: int,
) -> FittedStageModel:
    y_train = np.asarray(y_train, float)
    model = make_stage_estimator(spec, target, profile, seed)
    h2o_hi = float(np.nanmax(y_train) + 0.25) if target == "H2O" else None

    if spec.family in {"hgb", "et"}:
        encoder = NumericRefEncoder(use_ref=spec.use_ref).fit(x_train, refs_train)
        xx = encoder.transform(x_train, refs_train, zero_ref=False)
        model.fit(xx, y_train)
        fitted = ETMedianModel(model) if spec.family == "et" else model
        return FittedStageModel(spec, target, encoder, fitted, list(x_train.columns), h2o_hi)

    xx = x_train.copy()
    cat_features: Optional[List[str]] = None
    if spec.use_ref:
        rr = refs_train.astype(str).to_numpy(object).copy()
        if spec.ref_dropout > 0:
            rng = np.random.default_rng(seed + 314159)
            rr[rng.random(len(rr)) < spec.ref_dropout] = UNKNOWN_REF
        xx["RefCat"] = rr
        cat_features = ["RefCat"]
    try:
        model.fit(xx, y_train, cat_features=cat_features)
    except Exception as exc:
        if CAT_DEVICE_MODE == "gpu":
            # Some CatBoost/driver combinations fail on GPU categorical
            # training. Fall back once to CPU instead of aborting a long run.
            warnings.warn(f"CatBoost GPU fit failed ({exc}); retrying on CPU", RuntimeWarning)
            model = CatBoostRegressor(
                iterations=profile.cat_iterations,
                depth=profile.cat_depth,
                learning_rate=0.04,
                loss_function="RMSE",
                random_seed=seed,
                l2_leaf_reg=5.0,
                random_strength=0.30,
                border_count=64,
                verbose=False,
                allow_writing_files=False,
                thread_count=profile.threads,
                boosting_type="Plain",
                bootstrap_type="Bernoulli",
                subsample=profile.cat_subsample,
                rsm=profile.cat_rsm,
                leaf_estimation_iterations=1,
            )
            model.fit(xx, y_train, cat_features=cat_features)
        else:
            raise
    return FittedStageModel(spec, target, None, model, list(x_train.columns), h2o_hi)


def append_stage_context(chem: pd.DataFrame, target: str, pred: Mapping[str, np.ndarray]) -> pd.DataFrame:
    out = chem.copy()
    if target in {"P", "H2O"}:
        out["T_pred_chain"] = np.asarray(pred["T"], float)
    if target == "H2O":
        out["P_pred_chain"] = np.asarray(pred["P"], float)
    return out


# =============================================================================
# Strict cross-fitting and calibration
# =============================================================================
def crossfit_isotonic(
    raw_true: np.ndarray,
    raw_zero: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, IsotonicRegression]:
    raw_true = np.asarray(raw_true, float)
    raw_zero = np.asarray(raw_zero, float)
    y = np.asarray(y, float)
    cal_true = np.full(len(y), np.nan)
    cal_zero = np.full(len(y), np.nan)
    for fold in np.unique(fold_ids):
        tr = fold_ids != fold
        va = fold_ids == fold
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_true[tr], y[tr])
        cal_true[va] = iso.transform(raw_true[va])
        cal_zero[va] = iso.transform(raw_zero[va])
    full = IsotonicRegression(out_of_bounds="clip")
    full.fit(raw_true, y)
    return cal_true, cal_zero, full


@dataclass
class BranchChainResult:
    spec: BranchSpec
    oof_true: Dict[str, np.ndarray]
    oof_zero: Dict[str, np.ndarray]
    test_true: Dict[str, np.ndarray]
    test_zero: Dict[str, np.ndarray]
    stage_models: Dict[str, FittedStageModel]
    stage_calibrators: Dict[str, Optional[IsotonicRegression]]


def fit_branch_chain(
    spec: BranchSpec,
    chem_train: pd.DataFrame,
    refs_train: pd.Series,
    groups_train: np.ndarray,
    y_train: Mapping[str, np.ndarray],
    chem_test: pd.DataFrame,
    refs_test: pd.Series,
    profile: Profile,
    seed: int,
    logger: logging.Logger,
) -> BranchChainResult:
    n = len(chem_train)
    splits = make_group_splits(groups_train, profile.inner_splits)
    fold_ids = fold_id_from_splits(n, splits)
    oof_true = {t: np.full(n, np.nan) for t in TARGETS}
    oof_zero = {t: np.full(n, np.nan) for t in TARGETS}
    test_true: Dict[str, np.ndarray] = {}
    test_zero: Dict[str, np.ndarray] = {}
    stage_models: Dict[str, FittedStageModel] = {}
    stage_calibrators: Dict[str, Optional[IsotonicRegression]] = {}

    for stage_i, target in enumerate(TARGETS):
        logger.info("    branch=%s target=%s", spec.name, target)
        raw_true = np.full(n, np.nan)
        raw_zero = np.full(n, np.nan)
        for inner_i, (tr, va) in enumerate(splits):
            xtr = append_stage_context(
                chem_train.iloc[tr].reset_index(drop=True),
                target,
                {k: oof_true[k][tr] for k in TARGETS},
            )
            xva_true = append_stage_context(
                chem_train.iloc[va].reset_index(drop=True),
                target,
                {k: oof_true[k][va] for k in TARGETS},
            )
            xva_zero = append_stage_context(
                chem_train.iloc[va].reset_index(drop=True),
                target,
                {k: oof_zero[k][va] for k in TARGETS},
            )
            mdl = fit_stage_model(
                spec,
                target,
                xtr,
                refs_train.iloc[tr].reset_index(drop=True),
                np.asarray(y_train[target])[tr],
                profile,
                seed + stage_i * 10000 + inner_i * 101,
            )
            raw_true[va] = mdl.predict(
                xva_true,
                refs_train.iloc[va].reset_index(drop=True),
                zero_ref=False,
            )
            raw_zero[va] = mdl.predict(
                xva_zero,
                refs_train.iloc[va].reset_index(drop=True),
                zero_ref=True,
            )

        if target in {"P", "H2O"}:
            cal_true, cal_zero, calibrator = crossfit_isotonic(
                raw_true, raw_zero, np.asarray(y_train[target]), fold_ids
            )
            if target == "H2O":
                hi = float(np.nanmax(y_train[target]) + 0.25)
                cal_true = np.clip(cal_true, 0.0, hi)
                cal_zero = np.clip(cal_zero, 0.0, hi)
            oof_true[target] = cal_true
            oof_zero[target] = cal_zero
            stage_calibrators[target] = calibrator
        else:
            oof_true[target] = raw_true
            oof_zero[target] = raw_zero
            stage_calibrators[target] = None

        xfull = append_stage_context(
            chem_train.reset_index(drop=True),
            target,
            {k: oof_true[k] for k in TARGETS},
        )
        full_model = fit_stage_model(
            spec,
            target,
            xfull,
            refs_train.reset_index(drop=True),
            np.asarray(y_train[target]),
            profile,
            seed + stage_i * 10000 + 999,
        )
        stage_models[target] = full_model

        if len(chem_test) == 0:
            # Final full-data training does not require a held-out prediction set.
            # Keep empty arrays so downstream stages can still build empty context
            # frames without calling sklearn estimators on zero rows.
            test_true[target] = np.empty(0, dtype=float)
            test_zero[target] = np.empty(0, dtype=float)
        else:
            xtest_true = append_stage_context(
                chem_test.reset_index(drop=True), target, test_true
            )
            xtest_zero = append_stage_context(
                chem_test.reset_index(drop=True), target, test_zero
            )
            pred_true = full_model.predict(xtest_true, refs_test.reset_index(drop=True), zero_ref=False)
            pred_zero = full_model.predict(xtest_zero, refs_test.reset_index(drop=True), zero_ref=True)
            calibrator = stage_calibrators[target]
            if calibrator is not None:
                pred_true = calibrator.transform(pred_true)
                pred_zero = calibrator.transform(pred_zero)
            if target == "H2O":
                hi = float(np.nanmax(y_train[target]) + 0.25)
                pred_true = np.clip(pred_true, 0.0, hi)
                pred_zero = np.clip(pred_zero, 0.0, hi)
            test_true[target] = np.asarray(pred_true, float)
            test_zero[target] = np.asarray(pred_zero, float)

    return BranchChainResult(
        spec=spec,
        oof_true=oof_true,
        oof_zero=oof_zero,
        test_true=test_true,
        test_zero=test_zero,
        stage_models=stage_models,
        stage_calibrators=stage_calibrators,
    )


@dataclass
class LinearCalibrator:
    slope: float
    intercept: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        return self.slope * np.asarray(x, float) + self.intercept


@dataclass
class RobustBlend:
    branch_names: List[str]
    selected_branches: List[str]
    weights: np.ndarray
    intercept: float
    calibrator: Optional[Any]
    calibration: str
    strategy: str
    target: str
    cv_rmse: float
    best_single_rmse: float
    relative_gain: float
    optimizer_status: str
    n_iterations: int

    def predict(self, z: np.ndarray) -> np.ndarray:
        raw = np.asarray(z, float) @ self.weights + self.intercept
        if self.calibrator is not None:
            raw = self.calibrator.transform(raw)
        return np.asarray(raw, float)


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w >= 0, sum(w)=1}."""
    v = np.asarray(v, float)
    if v.size == 1:
        return np.ones(1, dtype=float)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        return np.repeat(1.0 / len(v), len(v))
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / rho
    w = np.maximum(v - theta, 0.0)
    total = float(np.sum(w))
    if not np.isfinite(total) or total <= 0:
        return np.repeat(1.0 / len(v), len(v))
    return w / total


def fit_projected_simplex(
    z: np.ndarray,
    y: np.ndarray,
    alpha: float,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, float, str, int]:
    """Stable convex simplex fit with fast SLSQP and projected fallback.

    The objective is centered and scaled before SLSQP optimization, and the
    exact gradient is supplied and validated. A projected FISTA solver remains
    as a deterministic fallback.
    """
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    if z.ndim != 2 or len(y) != len(z):
        raise ValueError("Invalid blend matrix")
    n_branch = z.shape[1]
    if n_branch == 1:
        intercept = float(np.mean(y - z[:, 0]))
        return np.ones(1), intercept, "single", 0

    z_mean = np.mean(z, axis=0)
    y_mean = float(np.mean(y))
    scale = float(np.std(y))
    if not np.isfinite(scale) or scale < 1e-12:
        scale = 1.0
    zc = (z - z_mean) / scale
    yc = (y - y_mean) / scale
    n = max(len(y), 1)

    hessian = (2.0 / n) * (zc.T @ zc) + 2.0 * alpha * np.eye(n_branch)
    linear = -(2.0 / n) * (zc.T @ yc)

    def objective(w: np.ndarray) -> float:
        return float(0.5 * w @ hessian @ w + linear @ w)

    def gradient(w: np.ndarray) -> np.ndarray:
        return hessian @ w + linear

    single_loss = np.mean((zc - yc[:, None]) ** 2, axis=0)
    x0 = np.zeros(n_branch, dtype=float)
    x0[int(np.argmin(single_loss))] = 1.0
    result = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_branch,
        constraints={
            "type": "eq",
            "fun": lambda w: float(np.sum(w) - 1.0),
            "jac": lambda w: np.ones_like(w),
        },
        options={"maxiter": 500, "ftol": 1e-12, "disp": False},
    )
    if (
        result.success
        and np.all(np.isfinite(result.x))
        and abs(float(np.sum(result.x)) - 1.0) < 1e-6
        and float(np.min(result.x)) >= -1e-7
    ):
        w = project_simplex(result.x)
        intercept = float(y_mean - z_mean @ w)
        return w, intercept, "slsqp_converged", int(getattr(result, "nit", 0))

    # Deterministic projected FISTA fallback.
    spectral = float(np.linalg.norm(zc, ord=2))
    lipschitz = 2.0 * spectral * spectral / n + 2.0 * alpha
    step = 1.0 / max(lipschitz, 1e-12)
    w = x0.copy()
    q = w.copy()
    t = 1.0
    for iteration in range(1, max_iter + 1):
        grad = (2.0 / n) * (zc.T @ (zc @ q - yc)) + 2.0 * alpha * q
        new_w = project_simplex(q - step * grad)
        if np.linalg.norm(new_w - w, ord=1) <= tol:
            w = new_w
            break
        new_t = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        q = new_w + ((t - 1.0) / new_t) * (new_w - w)
        w, t = new_w, new_t
    else:
        iteration = max_iter
    intercept = float(y_mean - z_mean @ w)
    prefix = "slsqp_failed_" + str(getattr(result, "message", "unknown")).replace(" ", "_")[:80]
    status = prefix + ("_fista_converged" if iteration < max_iter else "_fista_max_iter")
    return w, intercept, status, int(iteration)


def fit_linear_calibrator(raw: np.ndarray, y: np.ndarray) -> LinearCalibrator:
    raw = np.asarray(raw, float)
    y = np.asarray(y, float)
    var = float(np.var(raw))
    if not np.isfinite(var) or var < 1e-12:
        return LinearCalibrator(1.0, float(np.mean(y - raw)))
    slope = float(np.cov(raw, y, ddof=0)[0, 1] / var)
    # Prevent a small training fold from producing a pathological extrapolator.
    slope = float(np.clip(slope, 0.25, 2.0))
    intercept = float(np.mean(y) - slope * np.mean(raw))
    return LinearCalibrator(slope, intercept)


def fit_calibrator(raw: np.ndarray, y: np.ndarray, name: str) -> Optional[Any]:
    raw = np.asarray(raw, float)
    y = np.asarray(y, float)
    if name == "none":
        return None
    if name == "linear":
        return fit_linear_calibrator(raw, y)
    if name == "isotonic":
        if len(np.unique(raw)) < 8:
            return fit_linear_calibrator(raw, y)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw, y)
        return iso
    raise ValueError(name)


def apply_calibrator(raw: np.ndarray, calibrator: Optional[Any]) -> np.ndarray:
    if calibrator is None:
        return np.asarray(raw, float)
    return np.asarray(calibrator.transform(np.asarray(raw, float)), float)


def fit_raw_blend(
    z: np.ndarray,
    y: np.ndarray,
    selected: Sequence[int],
    strategy: str,
    alpha: float,
) -> Tuple[np.ndarray, float, str, int]:
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    selected = list(selected)
    if not selected:
        raise ValueError("No selected branches")
    full_w = np.zeros(z.shape[1], dtype=float)
    if strategy == "single":
        full_w[selected[0]] = 1.0
        return full_w, float(np.mean(y - z[:, selected[0]])), "single", 0
    if strategy == "equal":
        full_w[selected] = 1.0 / len(selected)
        return full_w, float(np.mean(y - z @ full_w)), "equal", 0
    if strategy == "simplex":
        local_w, intercept, status, n_iter = fit_projected_simplex(
            z[:, selected], y, alpha
        )
        full_w[selected] = local_w
        return full_w, intercept, status, n_iter
    raise ValueError(strategy)


def crossfit_blend_candidate(
    z: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
    selected: Sequence[int],
    strategy: str,
    calibration: str,
    alpha: float,
) -> Tuple[np.ndarray, float]:
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    fold_ids = np.asarray(fold_ids, int)
    pred = np.full(len(y), np.nan)
    for fold in np.unique(fold_ids):
        tr = fold_ids != fold
        va = fold_ids == fold
        w, intercept, _, _ = fit_raw_blend(z[tr], y[tr], selected, strategy, alpha)
        raw_tr = z[tr] @ w + intercept
        raw_va = z[va] @ w + intercept
        cal = fit_calibrator(raw_tr, y[tr], calibration)
        pred[va] = apply_calibrator(raw_va, cal)
    return pred, rmse(y, pred)


def select_forward_branches(
    z: np.ndarray,
    y: np.ndarray,
    fold_ids: np.ndarray,
    branch_names: Sequence[str],
    profile: Profile,
) -> List[int]:
    """Forward-select a compact complementary set using cross-fitted RMSE."""
    single_scores: List[float] = []
    for j in range(z.shape[1]):
        _, score = crossfit_blend_candidate(
            z, y, fold_ids, [j], "single", "none", profile.stack_alpha
        )
        single_scores.append(score)
    selected = [int(np.argmin(single_scores))]
    current = single_scores[selected[0]]

    while len(selected) < min(profile.max_blend_branches, z.shape[1]):
        best_candidate: Optional[int] = None
        best_score = current
        for j in range(z.shape[1]):
            if j in selected:
                continue
            proposal = selected + [j]
            _, score = crossfit_blend_candidate(
                z, y, fold_ids, proposal, "simplex", "none", profile.stack_alpha
            )
            if score < best_score:
                best_score = score
                best_candidate = j
        if best_candidate is None:
            break
        gain = (current - best_score) / max(current, 1e-12)
        if gain < profile.min_blend_gain:
            break
        selected.append(best_candidate)
        current = best_score
    return selected


def fit_robust_blend(
    z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    branch_names: Sequence[str],
    target: str,
    profile: Profile,
) -> Tuple[RobustBlend, Dict[str, Any]]:
    """Select branches, blending strategy, and calibration by grouped CV.

    Safety rule: a blend is retained only when its grouped-CV RMSE improves on
    the best calibrated single branch by at least profile.min_blend_gain.
    Otherwise the head falls back to that best single branch.
    """
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    splits = make_group_splits(np.asarray(groups, str), profile.inner_splits)
    fold_ids = fold_id_from_splits(len(y), splits)

    selected = select_forward_branches(z, y, fold_ids, branch_names, profile)
    calibration_options = ["none", "linear"]
    if target in {"P", "H2O"}:
        calibration_options.append("isotonic")

    candidates: List[Dict[str, Any]] = []
    # Every single branch remains eligible; forward selection must not force a
    # weaker branch set into the final head.
    for j, name in enumerate(branch_names):
        for cal_name in calibration_options:
            _, score = crossfit_blend_candidate(
                z, y, fold_ids, [j], "single", cal_name, profile.stack_alpha
            )
            candidates.append(
                dict(strategy="single", selected=[j], calibration=cal_name, cv_rmse=score)
            )

    if len(selected) > 1:
        for strategy in ("simplex", "equal"):
            for cal_name in calibration_options:
                _, score = crossfit_blend_candidate(
                    z, y, fold_ids, selected, strategy, cal_name, profile.stack_alpha
                )
                candidates.append(
                    dict(strategy=strategy, selected=list(selected), calibration=cal_name, cv_rmse=score)
                )

    best_single = min(
        (c for c in candidates if c["strategy"] == "single"),
        key=lambda c: c["cv_rmse"],
    )
    best = min(candidates, key=lambda c: c["cv_rmse"])
    relative_gain = (
        (best_single["cv_rmse"] - best["cv_rmse"]) / max(best_single["cv_rmse"], 1e-12)
    )
    if best["strategy"] != "single" and relative_gain < profile.min_blend_gain:
        best = best_single
        relative_gain = 0.0

    weights, intercept, status, n_iter = fit_raw_blend(
        z, y, best["selected"], best["strategy"], profile.stack_alpha
    )
    raw = z @ weights + intercept
    calibrator = fit_calibrator(raw, y, best["calibration"])
    selected_names = [branch_names[j] for j in best["selected"]]
    blend = RobustBlend(
        branch_names=list(branch_names),
        selected_branches=selected_names,
        weights=weights,
        intercept=intercept,
        calibrator=calibrator,
        calibration=best["calibration"],
        strategy=best["strategy"],
        target=target,
        cv_rmse=float(best["cv_rmse"]),
        best_single_rmse=float(best_single["cv_rmse"]),
        relative_gain=float(relative_gain),
        optimizer_status=status,
        n_iterations=n_iter,
    )
    audit = {
        "strategy": blend.strategy,
        "calibration": blend.calibration,
        "selected_branches": ";".join(blend.selected_branches),
        "cv_rmse": blend.cv_rmse,
        "best_single_rmse": blend.best_single_rmse,
        "relative_gain": blend.relative_gain,
        "optimizer_status": blend.optimizer_status,
        "optimizer_iterations": blend.n_iterations,
        "weight_sum": float(np.sum(blend.weights)),
    }
    return blend, audit


# =============================================================================
# Strict delta-An
# =============================================================================
def fit_eq_outer(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    x_test: pd.DataFrame,
    profile: Profile,
    seed: int,
) -> Tuple[np.ndarray, ExtraTreesRegressor, SimpleImputer]:
    imputer = SimpleImputer(strategy="median")
    xx_train = imputer.fit_transform(x_train)
    xx_test = imputer.transform(x_test)
    model = ExtraTreesRegressor(
        n_estimators=profile.eq_trees,
        random_state=seed,
        n_jobs=-1,
        max_features="sqrt",
        min_samples_leaf=1,
    )
    model.fit(xx_train, y_train)
    return model.predict(xx_test), model, imputer


# =============================================================================
# Outer evaluation
# =============================================================================
@dataclass
class EvaluationResult:
    oof: pd.DataFrame
    metrics: pd.DataFrame
    branch_metrics: pd.DataFrame
    fold_metrics: pd.DataFrame
    stack_weights: pd.DataFrame
    stack_audit: pd.DataFrame
    timings: pd.DataFrame


def run_outer_evaluation(
    pairs: pd.DataFrame,
    chem: pd.DataFrame,
    eqx: pd.DataFrame,
    group_col: str,
    profile: Profile,
    branches: Sequence[BranchSpec],
    logger: logging.Logger,
) -> EvaluationResult:
    groups = pairs[group_col].astype(str).to_numpy()
    splits = make_group_splits(groups, profile.outer_splits)
    refs = pairs[COL_REF].astype(str).reset_index(drop=True)
    y = {t: pairs[TARGET_COLUMN[t]].to_numpy(float) for t in TARGETS}
    n = len(pairs)

    out: Dict[Tuple[str, str], np.ndarray] = {
        (head, target): np.full(n, np.nan)
        for head in ("archive", "natural")
        for target in TARGETS
    }
    branch_out: Dict[Tuple[str, str, str], np.ndarray] = {
        (branch.name, head, target): np.full(n, np.nan)
        for branch in branches
        for head in ("archive", "natural")
        for target in TARGETS
    }
    delta_an_pred = np.full(n, np.nan)
    fold_assign = np.full(n, -1, dtype=int)
    weight_rows: List[Dict[str, Any]] = []
    stack_audit_rows: List[Dict[str, Any]] = []
    timing_rows: List[Dict[str, Any]] = []
    fold_metric_rows: List[Dict[str, Any]] = []

    for outer_i, (tr, te) in enumerate(splits):
        logger.info("OUTER %s fold %d/%d | train=%d test=%d", group_col, outer_i + 1, len(splits), len(tr), len(te))
        fold_assign[te] = outer_i
        train_groups = pairs.iloc[tr][COL_SAMPLE].astype(str).to_numpy()
        # Inner grouping remains Sample even in Ref-held-out outer evaluation.
        # The held-out Ref is excluded by the outer split; sample grouping controls
        # duplicate analyses inside the outer training archive.
        if group_col == COL_REF:
            train_groups = pairs.iloc[tr][COL_SAMPLE].astype(str).to_numpy()

        branch_results: Dict[str, BranchChainResult] = {}
        for branch_i, spec in enumerate(branches):
            logger.info("  fitting branch %s", spec.name)
            branch_started = time.perf_counter()
            result = fit_branch_chain(
                spec=spec,
                chem_train=chem.iloc[tr].reset_index(drop=True),
                refs_train=refs.iloc[tr].reset_index(drop=True),
                groups_train=train_groups,
                y_train={t: y[t][tr] for t in TARGETS},
                chem_test=chem.iloc[te].reset_index(drop=True),
                refs_test=refs.iloc[te].reset_index(drop=True),
                profile=profile,
                seed=SEED + outer_i * 100000 + branch_i * 1000,
                logger=logger,
            )
            branch_results[spec.name] = result
            timing_rows.append(
                {
                    "outer_group": group_col,
                    "outer_fold": outer_i,
                    "component": "branch",
                    "name": spec.name,
                    "seconds": time.perf_counter() - branch_started,
                }
            )
            for target in TARGETS:
                branch_out[(spec.name, "archive", target)][te] = result.test_true[target]
                branch_out[(spec.name, "natural", target)][te] = result.test_zero[target]

        branch_names = [b.name for b in branches]
        for head in ("archive", "natural"):
            mode_attr_oof = "oof_true" if head == "archive" else "oof_zero"
            mode_attr_test = "test_true" if head == "archive" else "test_zero"
            for target in TARGETS:
                z_train = np.column_stack(
                    [getattr(branch_results[b], mode_attr_oof)[target] for b in branch_names]
                )
                z_test = np.column_stack(
                    [getattr(branch_results[b], mode_attr_test)[target] for b in branch_names]
                )
                blend_started = time.perf_counter()
                blend, blend_audit = fit_robust_blend(
                    z_train,
                    y[target][tr],
                    train_groups,
                    branch_names,
                    target,
                    profile,
                )
                pred = blend.predict(z_test)
                timing_rows.append(
                    {
                        "outer_group": group_col,
                        "outer_fold": outer_i,
                        "component": "blend",
                        "name": f"{head}_{target}",
                        "seconds": time.perf_counter() - blend_started,
                    }
                )
                if target == "H2O":
                    pred = np.clip(pred, 0.0, float(np.nanmax(y[target][tr]) + 0.25))
                out[(head, target)][te] = pred
                for name, w in zip(branch_names, blend.weights):
                    weight_rows.append(
                        {
                            "outer_group": group_col,
                            "outer_fold": outer_i,
                            "head": head,
                            "target": target,
                            "branch": name,
                            "weight": float(w),
                            "intercept": float(blend.intercept),
                            "strategy": blend.strategy,
                            "calibration": blend.calibration,
                            "selected": name in blend.selected_branches,
                        }
                    )
                stack_audit_rows.append(
                    {
                        "outer_group": group_col,
                        "outer_fold": outer_i,
                        "head": head,
                        "target": target,
                        **blend_audit,
                    }
                )
                fold_metric_rows.append(
                    metric_row(
                        y[target][te],
                        pred,
                        target,
                        outer_group=group_col,
                        outer_fold=outer_i,
                        head=head,
                        model="Albitron-TPH2O_V1.0",
                    )
                )

        eq_pred, _, _ = fit_eq_outer(
            eqx.iloc[tr].reset_index(drop=True),
            pairs.iloc[tr]["An_obs_molpct"].to_numpy(float),
            train_groups,
            eqx.iloc[te].reset_index(drop=True),
            profile,
            SEED + 900000 + outer_i,
        )
        delta_an_pred[te] = pairs.iloc[te]["An_obs_molpct"].to_numpy(float) - eq_pred

    oof = pairs[[COL_REF, COL_SAMPLE]].copy()
    oof["outer_group"] = group_col
    oof["outer_fold"] = fold_assign
    for target in TARGETS:
        oof[f"{target}_obs"] = y[target]
        oof[f"{target}_archive_pred"] = out[("archive", target)]
        oof[f"{target}_natural_pred"] = out[("natural", target)]
        for spec in branches:
            oof[f"{target}_archive_{spec.name}"] = branch_out[(spec.name, "archive", target)]
            oof[f"{target}_natural_{spec.name}"] = branch_out[(spec.name, "natural", target)]
    oof["An_obs_molpct"] = pairs["An_obs_molpct"].to_numpy(float)
    oof["delta_An_strict"] = delta_an_pred

    metrics_rows: List[Dict[str, Any]] = []
    for head in ("archive", "natural"):
        for target in TARGETS:
            metrics_rows.append(
                metric_row(
                    y[target],
                    out[(head, target)],
                    target,
                    outer_group=group_col,
                    head=head,
                    model="Albitron-TPH2O_V1.0",
                )
            )

    branch_metric_rows: List[Dict[str, Any]] = []
    for spec in branches:
        for head in ("archive", "natural"):
            for target in TARGETS:
                branch_metric_rows.append(
                    metric_row(
                        y[target],
                        branch_out[(spec.name, head, target)],
                        target,
                        outer_group=group_col,
                        head=head,
                        model=spec.name,
                    )
                )

    return EvaluationResult(
        oof=oof,
        metrics=pd.DataFrame(metrics_rows),
        branch_metrics=pd.DataFrame(branch_metric_rows),
        fold_metrics=pd.DataFrame(fold_metric_rows),
        stack_weights=pd.DataFrame(weight_rows),
        stack_audit=pd.DataFrame(stack_audit_rows),
        timings=pd.DataFrame(timing_rows),
    )


# =============================================================================
# Conditional metrics and benchmark comparison
# =============================================================================
def delta_an_performance(oof: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    thresholds = [5.0, 10.0, 15.0, 20.0, np.inf]
    for head in ("archive", "natural"):
        for threshold in thresholds:
            mask = np.abs(oof["delta_An_strict"].to_numpy(float)) <= threshold
            label = "all" if np.isinf(threshold) else f"abs_delta_An_le_{threshold:g}"
            for target in TARGETS:
                y = oof[f"{target}_obs"].to_numpy(float)[mask]
                p = oof[f"{target}_{head}_pred"].to_numpy(float)[mask]
                if len(y) < 10:
                    continue
                rows.append(
                    metric_row(
                        y,
                        p,
                        target,
                        head=head,
                        subset=label,
                        threshold=threshold,
                        subset_fraction=float(np.mean(mask)),
                    )
                )
    return pd.DataFrame(rows)


def benchmark_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compare release RMSE values with the published Cutler et al. (2024) benchmark."""
    rows: List[Dict[str, Any]] = []
    for _, r in metrics.iterrows():
        target = str(r["target"])
        current = float(r["RMSE"])
        cutler = CUTLER_INDEPENDENT[target]
        rows.append({
            "outer_group": r["outer_group"],
            "head": r["head"],
            "target": target,
            "Albitron_V1_0_RMSE": current,
            "Cutler_2024_published_RMSE": cutler,
            "relative_difference_vs_Cutler_pct": 100.0 * (cutler - current) / cutler,
            "comparison_scope": "external_published_benchmark_different_archive_and_validation",
        })
    return pd.DataFrame(rows)


# =============================================================================
# Optional final full-data bundle
# =============================================================================
@dataclass
class FinalHead:
    blends: Dict[str, RobustBlend]


@dataclass
class FinalBundle:
    version: str
    profile: Dict[str, Any]
    feature_columns: List[str]
    eq_feature_columns: List[str]
    branch_specs: List[Dict[str, Any]]
    branches: Dict[str, BranchChainResult]
    heads: Dict[str, FinalHead]
    eq_model: Any
    eq_imputer: Any
    metadata: Dict[str, Any]


def train_final_bundle(
    pairs: pd.DataFrame,
    chem: pd.DataFrame,
    eqx: pd.DataFrame,
    profile: Profile,
    branches: Sequence[BranchSpec],
    logger: logging.Logger,
) -> FinalBundle:
    logger.info("Training final full-data Albitron-TPH2O V1.0 bundle")
    refs = pairs[COL_REF].astype(str).reset_index(drop=True)
    groups = pairs[COL_SAMPLE].astype(str).to_numpy()
    y = {t: pairs[TARGET_COLUMN[t]].to_numpy(float) for t in TARGETS}
    branch_results: Dict[str, BranchChainResult] = {}
    for i, spec in enumerate(branches):
        logger.info("  final branch %s", spec.name)
        branch_results[spec.name] = fit_branch_chain(
            spec,
            chem.reset_index(drop=True),
            refs,
            groups,
            y,
            chem.iloc[:0].copy(),
            refs.iloc[:0].copy(),
            profile,
            SEED + 700000 + i * 1000,
            logger,
        )

    branch_names = [b.name for b in branches]
    heads: Dict[str, FinalHead] = {}
    for head in ("archive", "natural"):
        attr = "oof_true" if head == "archive" else "oof_zero"
        blends: Dict[str, RobustBlend] = {}
        for target in TARGETS:
            z = np.column_stack([getattr(branch_results[b], attr)[target] for b in branch_names])
            blends[target], _ = fit_robust_blend(
                z, y[target], groups, branch_names, target, profile
            )
        heads[head] = FinalHead(blends)

    eq_imp = SimpleImputer(strategy="median")
    xx = eq_imp.fit_transform(eqx)
    eq_model = ExtraTreesRegressor(
        n_estimators=profile.eq_trees,
        random_state=SEED + 999999,
        n_jobs=-1,
        max_features="sqrt",
        min_samples_leaf=1,
    ).fit(xx, pairs["An_obs_molpct"].to_numpy(float))

    return FinalBundle(
        version="Albitron-TPH2O_V1.0",
        profile=asdict(profile),
        feature_columns=list(chem.columns),
        eq_feature_columns=list(eqx.columns),
        branch_specs=[asdict(b) for b in branches],
        branches=branch_results,
        heads=heads,
        eq_model=eq_model,
        eq_imputer=eq_imp,
        metadata={"n_rows": len(pairs), "n_refs": int(pairs[COL_REF].nunique()), "n_samples": int(pairs[COL_SAMPLE].nunique())},
    )



# =============================================================================
# Portable export and versioned feature archive
# =============================================================================
def _schema_sha256(columns: Sequence[str]) -> str:
    payload = json.dumps(list(columns), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_feature_archive_bundle(
    pairs: pd.DataFrame,
    chem: pd.DataFrame,
    eqx: pd.DataFrame,
    data_path: Path,
    p_bound: float,
    clean_femg: bool,
) -> Dict[str, Any]:
    """Create a small, explicit archive used by support and application code.

    The bundle intentionally stores the exact row-aligned feature matrices, not
    only column names. This lets the support workflow use the released feature
    space without recomputing or silently drifting from the prediction core.
    """
    id_cols = [c for c in [COL_REF, COL_SAMPLE, "T_C", "P_MPa", "H2O_wt", "An_obs_molpct"] if c in pairs.columns]
    row_table = pairs[id_cols].reset_index(drop=True).copy()
    return {
        "format": "AlbitronFeatureArchiveV1",
        "version": "Albitron-TPH2O_V1.0",
        "created_unix": time.time(),
        "source_data_file": data_path.name,
        "source_data_sha256": sha256_file(data_path),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "p_bound_mpa": float(p_bound),
        "clean_femg": bool(clean_femg),
        "unknown_ref_token": UNKNOWN_REF,
        "oxide_basis": list(OX),
        "raw_pair_columns": list(pairs.columns),
        "chemistry_feature_columns": list(chem.columns),
        "equilibrium_feature_columns": list(eqx.columns),
        "chemistry_feature_schema_sha256": _schema_sha256(chem.columns),
        "equilibrium_feature_schema_sha256": _schema_sha256(eqx.columns),
        "chemistry_feature_medians": chem.median(numeric_only=True).to_dict(),
        "equilibrium_feature_medians": eqx.median(numeric_only=True).to_dict(),
        "row_table": row_table,
        "chemistry_features": chem.reset_index(drop=True).copy(),
        "equilibrium_features": eqx.reset_index(drop=True).copy(),
        "n_rows": int(len(pairs)),
        "n_refs": int(pairs[COL_REF].nunique()),
        "n_samples": int(pairs[COL_SAMPLE].nunique()),
    }


def _portable_calibrator(calibrator: Optional[Any]) -> Optional[Any]:
    if calibrator is None:
        return None
    if isinstance(calibrator, LinearCalibrator):
        return {
            "kind": "linear",
            "slope": float(calibrator.slope),
            "intercept": float(calibrator.intercept),
        }
    # sklearn IsotonicRegression is already portable through joblib.
    return {"kind": "sklearn", "object": calibrator}


def _portable_stage_model(stage: FittedStageModel) -> Dict[str, Any]:
    encoder: Optional[Dict[str, Any]] = None
    if stage.encoder is not None:
        encoder = {
            "use_ref": bool(stage.encoder.use_ref),
            "columns": list(stage.encoder.columns),
            "imputer": stage.encoder.imputer,
            "ref_encoder": stage.encoder.ref_encoder,
        }
    estimator = stage.model
    aggregation = "native"
    if isinstance(stage.model, ETMedianModel):
        estimator = stage.model.model
        aggregation = "tree_median"
    return {
        "spec": asdict(stage.spec),
        "target": stage.target,
        "encoder": encoder,
        "estimator": estimator,
        "aggregation": aggregation,
        "feature_columns": list(stage.feature_columns),
        "h2o_hi": None if stage.h2o_hi is None else float(stage.h2o_hi),
    }


def to_portable_model_bundle(bundle: FinalBundle, data_path: Path) -> Dict[str, Any]:
    """Convert custom dataclasses to a plain-dict joblib format.

    Saving dataclasses from a script can pickle them as ``__main__.ClassName``,
    which is fragile when another program loads the file. This export contains
    only plain containers plus sklearn/CatBoost estimators, so it can be loaded
    from independent application and support scripts.
    """
    portable_branches: Dict[str, Any] = {}
    for name, branch in bundle.branches.items():
        portable_branches[name] = {
            "spec": asdict(branch.spec),
            "stage_models": {
                target: _portable_stage_model(model)
                for target, model in branch.stage_models.items()
            },
            "stage_calibrators": {
                target: _portable_calibrator(cal)
                for target, cal in branch.stage_calibrators.items()
            },
            # Retain full-archive OOF branch predictions for reproducibility and support analysis.
            "oof_true": {k: np.asarray(v, float) for k, v in branch.oof_true.items()},
            "oof_zero": {k: np.asarray(v, float) for k, v in branch.oof_zero.items()},
        }

    portable_heads: Dict[str, Any] = {}
    for head_name, head in bundle.heads.items():
        portable_heads[head_name] = {}
        for target, blend in head.blends.items():
            portable_heads[head_name][target] = {
                "branch_names": list(blend.branch_names),
                "selected_branches": list(blend.selected_branches),
                "weights": np.asarray(blend.weights, float),
                "intercept": float(blend.intercept),
                "calibrator": _portable_calibrator(blend.calibrator),
                "calibration": blend.calibration,
                "strategy": blend.strategy,
                "target": blend.target,
                "cv_rmse": float(blend.cv_rmse),
                "best_single_rmse": float(blend.best_single_rmse),
                "relative_gain": float(blend.relative_gain),
                "optimizer_status": blend.optimizer_status,
                "n_iterations": int(blend.n_iterations),
            }

    return {
        "format": "AlbitronPortablePredictionBundleV1",
        "version": "Albitron-TPH2O_V1.0",
        "created_unix": time.time(),
        "source_data_file": data_path.name,
        "source_data_sha256": sha256_file(data_path),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "profile": dict(bundle.profile),
        "feature_columns": list(bundle.feature_columns),
        "eq_feature_columns": list(bundle.eq_feature_columns),
        "feature_schema_sha256": _schema_sha256(bundle.feature_columns),
        "eq_feature_schema_sha256": _schema_sha256(bundle.eq_feature_columns),
        "branch_specs": list(bundle.branch_specs),
        "branches": portable_branches,
        "heads": portable_heads,
        "eq_model": bundle.eq_model,
        "eq_imputer": bundle.eq_imputer,
        "metadata": dict(bundle.metadata),
        "unknown_ref_token": UNKNOWN_REF,
        "target_order": list(TARGETS),
    }


def _portable_apply_calibrator(values: np.ndarray, packed: Optional[Any]) -> np.ndarray:
    values = np.asarray(values, float)
    if packed is None:
        return values
    kind = packed.get("kind")
    if kind == "linear":
        return float(packed["slope"]) * values + float(packed["intercept"])
    if kind == "sklearn":
        return np.asarray(packed["object"].transform(values), float)
    raise ValueError(f"Unknown calibrator kind: {kind}")


def _portable_transform_numeric(
    x: pd.DataFrame,
    refs: pd.Series,
    encoder: Mapping[str, Any],
    zero_ref: bool,
) -> np.ndarray:
    columns = list(encoder["columns"])
    numeric = encoder["imputer"].transform(x[columns]).astype(np.float32)
    if not bool(encoder["use_ref"]):
        return numeric
    ref_encoder = encoder["ref_encoder"]
    values = (
        np.full(len(x), UNKNOWN_REF, dtype=object)
        if zero_ref
        else refs.astype(str).to_numpy(object)
    )
    onehot = ref_encoder.transform(values.reshape(-1, 1)).astype(np.float32)
    return np.hstack([numeric, onehot])


def _portable_stage_predict(
    packed: Mapping[str, Any],
    x: pd.DataFrame,
    refs: pd.Series,
    zero_ref: bool,
) -> np.ndarray:
    spec = packed["spec"]
    family = spec["family"]
    if family in {"hgb", "et"}:
        xx = _portable_transform_numeric(x, refs, packed["encoder"], zero_ref)
        estimator = packed["estimator"]
        if packed.get("aggregation") == "tree_median":
            pred = np.median(
                np.stack([tree.predict(xx) for tree in estimator.estimators_], axis=0),
                axis=0,
            )
        else:
            pred = estimator.predict(xx)
    elif family == "cat":
        xx = x.copy()
        if bool(spec["use_ref"]):
            xx["RefCat"] = (
                UNKNOWN_REF if zero_ref else refs.astype(str).to_numpy()
            )
        pred = packed["estimator"].predict(xx)
    else:
        raise ValueError(f"Unknown family: {family}")
    pred = np.asarray(pred, float)
    if packed["target"] == "H2O" and packed.get("h2o_hi") is not None:
        pred = np.clip(pred, 0.0, float(packed["h2o_hi"]))
    return pred


def predict_portable_bundle(
    portable: Mapping[str, Any],
    chemistry_features: pd.DataFrame,
    refs: Sequence[str],
    equilibrium_features: Optional[pd.DataFrame] = None,
    head: str = "natural",
) -> pd.DataFrame:
    """Predict from a loaded portable joblib using the released feature schema.

    ``head='natural'`` sets all Ref inputs to the unknown token. ``head='archive'``
    uses the supplied Ref labels. The function expects chemistry features in the
    exact released schema; natural-application code should generate them through
    ``chemistry_feature_df`` from this same script version.
    """
    if head not in {"archive", "natural"}:
        raise ValueError("head must be 'archive' or 'natural'")
    chem = chemistry_features.copy()
    expected = list(portable["feature_columns"])
    missing = [c for c in expected if c not in chem.columns]
    if missing:
        raise ValueError(f"Missing chemistry features: {missing}")
    chem = chem[expected].reset_index(drop=True)
    refs_s = pd.Series(list(refs), dtype=str).reset_index(drop=True)
    if len(refs_s) != len(chem):
        raise ValueError("refs length does not match chemistry feature rows")
    zero_ref = head == "natural"

    branch_predictions: Dict[str, Dict[str, np.ndarray]] = {}
    for branch_name, branch in portable["branches"].items():
        chain: Dict[str, np.ndarray] = {}
        for target in TARGETS:
            xstage = append_stage_context(chem, target, chain)
            pred = _portable_stage_predict(
                branch["stage_models"][target], xstage, refs_s, zero_ref
            )
            pred = _portable_apply_calibrator(
                pred, branch["stage_calibrators"].get(target)
            )
            if target == "H2O":
                hi = branch["stage_models"][target].get("h2o_hi")
                if hi is not None:
                    pred = np.clip(pred, 0.0, float(hi))
            chain[target] = np.asarray(pred, float)
        branch_predictions[branch_name] = chain

    out = pd.DataFrame(index=np.arange(len(chem)))
    for target in TARGETS:
        blend = portable["heads"][head][target]
        z = np.column_stack(
            [branch_predictions[name][target] for name in blend["branch_names"]]
        )
        pred = z @ np.asarray(blend["weights"], float) + float(blend["intercept"])
        pred = _portable_apply_calibrator(pred, blend.get("calibrator"))
        if target == "H2O":
            pred = np.clip(pred, 0.0, np.inf)
        out[f"{target}_{head}"] = pred

    if equilibrium_features is not None:
        eq = equilibrium_features[list(portable["eq_feature_columns"])].reset_index(drop=True)
        eq_imp = portable["eq_imputer"].transform(eq)
        out["An_pred"] = portable["eq_model"].predict(eq_imp)
    return out

# =============================================================================
# Output
# =============================================================================
def write_excel(out_path: Path, tables: Mapping[str, pd.DataFrame]) -> None:
    try:
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            for name, df in tables.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
    except Exception as exc:
        # CSV outputs remain authoritative if openpyxl is unavailable.
        print(f"Warning: Excel workbook not written: {exc}", file=sys.stderr)


def parse_branch_names(text: str) -> List[BranchSpec]:
    lookup = {b.name: b for b in AVAILABLE_BRANCHES}
    names = [x.strip() for x in text.split(",") if x.strip()]
    unknown = [x for x in names if x not in lookup]
    if unknown:
        raise ValueError(f"Unknown branches: {unknown}. Available: {sorted(lookup)}")
    return [lookup[x] for x in names]


def resolve_cat_device(requested: str) -> str:
    if requested in {"cpu", "gpu"}:
        return requested
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return "cpu"
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return "gpu" if result.returncode == 0 and result.stdout.strip() else "cpu"
    except Exception:
        return "cpu"


def environment_manifest(data_path: Path, profile: Profile, branches: Sequence[BranchSpec]) -> Dict[str, Any]:
    import sklearn
    import scipy
    try:
        import catboost
        cat_version = catboost.__version__
    except Exception:
        cat_version = None
    return {
        "timestamp_unix": time.time(),
        "data_path": str(data_path),
        "data_sha256": sha256_file(data_path),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "catboost": cat_version,
        "joblib": joblib.__version__,
        "catboost_device": CAT_DEVICE_MODE,
        "profile": asdict(profile),
        "branches": [asdict(b) for b in branches],
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Albitron-TPH2O V1.0 prediction and validation workflow")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--p-bound", type=float, default=P_BOUND)
    parser.add_argument("--skip-ref-holdout", action="store_true")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--save-final-model", dest="save_final_model", action="store_true",
        help="Save the portable final prediction bundle (default).",
    )
    model_group.add_argument(
        "--no-save-final-model", dest="save_final_model", action="store_false",
        help="Run evaluation without fitting/exporting the final full-archive bundle.",
    )
    feature_group = parser.add_mutually_exclusive_group()
    feature_group.add_argument(
        "--save-feature-bundle", dest="save_feature_bundle", action="store_true",
        help="Save the released chemistry/equilibrium feature archive joblib (default).",
    )
    feature_group.add_argument(
        "--no-save-feature-bundle", dest="save_feature_bundle", action="store_false",
        help="Do not save the feature archive joblib.",
    )
    parser.set_defaults(save_final_model=True, save_feature_bundle=True)
    parser.add_argument("--keep-femg-ratios", action="store_true", help="Retain the unstable Fe/Mg ratio features for sensitivity testing")
    parser.add_argument(
        "--branch-preset",
        choices=sorted(BRANCH_PRESETS),
        default="optimized",
        help="optimized uses the release branch set; all additionally includes the 20% study-label-dropout branch",
    )
    parser.add_argument(
        "--branches",
        default="",
        help="Optional comma-separated branch names; overrides --branch-preset",
    )
    parser.add_argument(
        "--cat-device",
        choices=("auto", "cpu", "gpu"),
        default="cpu",
        help="CatBoost device. GPU is faster for screening; CPU is the reproducible default",
    )
    args = parser.parse_args()

    data_path = args.data.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(out_dir)
    profile = PROFILES[args.profile]
    branches = parse_branch_names(args.branches) if args.branches.strip() else list(BRANCH_PRESETS[args.branch_preset])
    global CAT_DEVICE_MODE
    CAT_DEVICE_MODE = resolve_cat_device(args.cat_device)

    logger.info("Albitron-TPH2O V1.0 started")
    logger.info("data=%s", data_path)
    logger.info("out=%s", out_dir)
    logger.info("profile=%s", profile.name)
    logger.info("branches=%s", [b.name for b in branches])
    logger.info("catboost_device=%s", CAT_DEVICE_MODE)
    if any(b.family == "cat" for b in branches) and CatBoostRegressor is None:
        raise RuntimeError(f"CatBoost unavailable: {CATBOOST_IMPORT_ERROR}")

    manifest = environment_manifest(data_path, profile, branches)
    manifest.update(
        {
            "default_profile_is_full": True,
            "save_final_model": bool(args.save_final_model),
            "save_feature_bundle": bool(args.save_feature_bundle),
            "skip_ref_holdout": bool(args.skip_ref_holdout),
            "p_bound_mpa": float(args.p_bound),
            "clean_femg": not bool(args.keep_femg_ratios),
        }
    )
    (out_dir / "01_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    raw = safe_read(data_path)
    pairs = build_pairs(raw, args.p_bound)
    chem = chemistry_feature_df(pairs, clean_femg=not args.keep_femg_ratios)
    eqx = eq_feature_df(pairs)

    data_summary = pd.DataFrame(
        [
            {
                "n_rows": len(pairs),
                "n_samples": pairs[COL_SAMPLE].nunique(),
                "n_refs": pairs[COL_REF].nunique(),
                "P_min": pairs["P_MPa"].min(),
                "P_max": pairs["P_MPa"].max(),
                "T_min": pairs["T_C"].min(),
                "T_max": pairs["T_C"].max(),
                "H2O_min": pairs["H2O_wt"].min(),
                "H2O_max": pairs["H2O_wt"].max(),
                "n_features": chem.shape[1],
                "clean_femg": not args.keep_femg_ratios,
            }
        ]
    )
    data_summary.to_csv(out_dir / "02_data_summary.csv", index=False, encoding="utf-8-sig")
    feature_audit(chem).to_csv(out_dir / "03_feature_audit.csv", index=False, encoding="utf-8-sig")

    if args.save_feature_bundle:
        feature_bundle = build_feature_archive_bundle(
            pairs=pairs,
            chem=chem,
            eqx=eqx,
            data_path=data_path,
            p_bound=args.p_bound,
            clean_femg=not args.keep_femg_ratios,
        )
        feature_path = out_dir / "Albitron-TPH2O_V1.0_feature_archive.joblib"
        joblib.dump(feature_bundle, feature_path, compress=3)
        feature_manifest = {
            "path": str(feature_path),
            "sha256": sha256_file(feature_path),
            "size_bytes": feature_path.stat().st_size,
            "format": feature_bundle["format"],
            "version": feature_bundle["version"],
            "n_rows": feature_bundle["n_rows"],
            "n_features": len(feature_bundle["chemistry_feature_columns"]),
            "chemistry_feature_schema_sha256": feature_bundle["chemistry_feature_schema_sha256"],
            "equilibrium_feature_schema_sha256": feature_bundle["equilibrium_feature_schema_sha256"],
        }
        (out_dir / "04_feature_bundle_manifest.json").write_text(
            json.dumps(feature_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Saved release feature archive: %s", feature_path)

    sample_result = run_outer_evaluation(
        pairs, chem, eqx, COL_SAMPLE, profile, branches, logger
    )
    sample_result.oof.to_csv(out_dir / "10_sample_group_oof_predictions.csv", index=False, encoding="utf-8-sig")
    sample_result.metrics.to_csv(out_dir / "11_sample_group_metrics.csv", index=False, encoding="utf-8-sig")
    sample_result.branch_metrics.to_csv(out_dir / "12_sample_group_branch_metrics.csv", index=False, encoding="utf-8-sig")
    sample_result.fold_metrics.to_csv(out_dir / "13_sample_group_fold_metrics.csv", index=False, encoding="utf-8-sig")
    sample_result.stack_weights.to_csv(out_dir / "14_sample_group_stack_weights.csv", index=False, encoding="utf-8-sig")
    sample_result.stack_audit.to_csv(out_dir / "16_sample_group_stack_audit.csv", index=False, encoding="utf-8-sig")
    sample_result.timings.to_csv(out_dir / "17_sample_group_timings.csv", index=False, encoding="utf-8-sig")
    delta_df = delta_an_performance(sample_result.oof)
    delta_df.to_csv(out_dir / "15_delta_an_conditional_metrics.csv", index=False, encoding="utf-8-sig")

    all_metrics = [sample_result.metrics]
    tables: Dict[str, pd.DataFrame] = {
        "data_summary": data_summary,
        "sample_metrics": sample_result.metrics,
        "sample_branch": sample_result.branch_metrics,
        "sample_folds": sample_result.fold_metrics,
        "sample_weights": sample_result.stack_weights,
        "sample_stack_audit": sample_result.stack_audit,
        "sample_timings": sample_result.timings,
        "delta_An": delta_df,
    }

    if not args.skip_ref_holdout:
        ref_result = run_outer_evaluation(
            pairs, chem, eqx, COL_REF, profile, branches, logger
        )
        ref_result.oof.to_csv(out_dir / "20_ref_holdout_oof_predictions.csv", index=False, encoding="utf-8-sig")
        ref_result.metrics.to_csv(out_dir / "21_ref_holdout_metrics.csv", index=False, encoding="utf-8-sig")
        ref_result.branch_metrics.to_csv(out_dir / "22_ref_holdout_branch_metrics.csv", index=False, encoding="utf-8-sig")
        ref_result.fold_metrics.to_csv(out_dir / "23_ref_holdout_fold_metrics.csv", index=False, encoding="utf-8-sig")
        ref_result.stack_weights.to_csv(out_dir / "24_ref_holdout_stack_weights.csv", index=False, encoding="utf-8-sig")
        ref_result.stack_audit.to_csv(out_dir / "25_ref_holdout_stack_audit.csv", index=False, encoding="utf-8-sig")
        ref_result.timings.to_csv(out_dir / "26_ref_holdout_timings.csv", index=False, encoding="utf-8-sig")
        all_metrics.append(ref_result.metrics)
        tables.update(
            {
                "ref_metrics": ref_result.metrics,
                "ref_branch": ref_result.branch_metrics,
                "ref_folds": ref_result.fold_metrics,
                "ref_weights": ref_result.stack_weights,
                "ref_stack_audit": ref_result.stack_audit,
                "ref_timings": ref_result.timings,
            }
        )

    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    comparison = benchmark_comparison(combined_metrics)
    combined_metrics.to_csv(out_dir / "30_all_primary_metrics.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(out_dir / "31_benchmark_comparison.csv", index=False, encoding="utf-8-sig")
    tables["all_metrics"] = combined_metrics
    tables["benchmark"] = comparison

    if args.save_final_model:
        bundle = train_final_bundle(pairs, chem, eqx, profile, branches, logger)
        portable_bundle = to_portable_model_bundle(bundle, data_path)
        model_path = out_dir / "Albitron-TPH2O_V1.0_model.joblib"
        joblib.dump(portable_bundle, model_path, compress=3)

        # Load the file back in an independent plain-container form and perform
        # a small finite-prediction check before declaring the export valid.
        loaded = joblib.load(model_path)
        smoke_n = min(8, len(chem))
        smoke_archive = predict_portable_bundle(
            loaded,
            chem.iloc[:smoke_n],
            pairs[COL_REF].astype(str).iloc[:smoke_n],
            equilibrium_features=eqx.iloc[:smoke_n],
            head="archive",
        )
        smoke_natural = predict_portable_bundle(
            loaded,
            chem.iloc[:smoke_n],
            pairs[COL_REF].astype(str).iloc[:smoke_n],
            equilibrium_features=eqx.iloc[:smoke_n],
            head="natural",
        )
        smoke = pd.concat(
            [
                pairs[[COL_REF, COL_SAMPLE]].iloc[:smoke_n].reset_index(drop=True),
                smoke_archive,
                smoke_natural.drop(columns=["An_pred"], errors="ignore"),
            ],
            axis=1,
        )
        numeric_smoke = smoke.select_dtypes(include=[np.number]).to_numpy(float)
        if not np.all(np.isfinite(numeric_smoke)):
            raise RuntimeError("Portable model check produced non-finite predictions")
        smoke.to_csv(out_dir / "42_portable_model_smoke_test.csv", index=False, encoding="utf-8-sig")

        model_manifest = {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
            "format": loaded["format"],
            "version": loaded["version"],
            "profile_name": loaded["profile"]["name"],
            "feature_schema_sha256": loaded["feature_schema_sha256"],
            "eq_feature_schema_sha256": loaded["eq_feature_schema_sha256"],
            "smoke_test_rows": smoke_n,
            "smoke_test_passed": True,
        }
        (out_dir / "40_final_model_manifest.json").write_text(
            json.dumps(model_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info("Saved portable model: %s", model_path)

    write_excel(out_dir / "Albitron-TPH2O_V1.0_key_results.xlsx", tables)

    logger.info("PRIMARY METRICS\n%s", combined_metrics.to_string(index=False))
    logger.info("BENCHMARK COMPARISON\n%s", comparison.to_string(index=False))
    logger.info("Finished successfully")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted by user", file=sys.stderr)
        raise
    except Exception:
        traceback.print_exc()
        raise
