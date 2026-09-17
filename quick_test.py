#!/usr/bin/env python3
"""Quick functional test for Albitron-TPH2O V1.0.

The test loads the released prediction model, reads a small example table, runs
T-P-H2O prediction with the natural-sample configuration, and verifies that the
required outputs are finite. With --download, the required model files are
retrieved from the permanent Zenodo release.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ZENODO_RECORD_ID = "22183009"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
MODEL_NAME = "Albitron-TPH2O_V1.0_model.joblib"
SUPPORT_NAME = "Albitron-TPH2O_V1.0_support.joblib"
REFERENCE_NAME = "42_portable_model_smoke_test.csv"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def get_zenodo_files() -> dict[str, str]:
    request = urllib.request.Request(
        ZENODO_API, headers={"User-Agent": "Albitron-TPH2O/1.0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        record = json.loads(response.read().decode("utf-8"))
    files: dict[str, str] = {}
    for item in record.get("files", []):
        name = item.get("key") or item.get("filename")
        links = item.get("links", {})
        url = links.get("self") or links.get("download")
        if name and url:
            files[str(name)] = str(url)
    if not files:
        raise RuntimeError("No downloadable files were returned by the Zenodo record")
    return files


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Albitron-TPH2O/1.0"})
    print(f"Downloading {destination.name} ...")
    with urllib.request.urlopen(request, timeout=180) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)


def extract_named_file(archive: Path, target_name: str, destination: Path) -> bool:
    with zipfile.ZipFile(archive) as zf:
        matches = [member for member in zf.namelist() if Path(member).name == target_name]
        if not matches:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(matches[0]) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return True


def obtain_file(
    files: dict[str, str],
    target_name: str,
    archives: tuple[str, ...],
    destination: Path,
    cache_dir: Path,
    required: bool = True,
) -> Path | None:
    if destination.exists():
        return destination
    if target_name in files:
        download(files[target_name], destination)
        return destination
    for archive_name in archives:
        if archive_name not in files:
            continue
        archive = cache_dir / archive_name
        if not archive.exists():
            download(files[archive_name], archive)
        if extract_named_file(archive, target_name, destination):
            return destination
    if required:
        raise FileNotFoundError(
            f"Could not locate {target_name} in the Zenodo release. "
            f"Available files: {sorted(files)}"
        )
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download the released model files from Zenodo if they are not present locally",
    )
    parser.add_argument("--model", type=Path, default=None, help="Path to the released prediction model")
    parser.add_argument("--support", type=Path, default=None, help="Path to the released support model")
    parser.add_argument("--input", type=Path, default=None, help="Path to the quick-test input table")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    release_dir = root / ".albitron_release"
    cache_dir = release_dir / "cache"
    model_path = (args.model or release_dir / MODEL_NAME).resolve()
    support_path = (args.support or release_dir / SUPPORT_NAME).resolve()
    input_path = (args.input or root / "data" / "quick_test_input.csv").resolve()
    reference_path = release_dir / REFERENCE_NAME

    if args.download:
        files = get_zenodo_files()
        obtain_file(files, MODEL_NAME, ("models.zip", "software.zip"), model_path, cache_dir)
        obtain_file(files, SUPPORT_NAME, ("models.zip", "software.zip"), support_path, cache_dir, required=False)
        obtain_file(files, REFERENCE_NAME, ("outputs.zip", "code.zip"), reference_path, cache_dir, required=False)

    if not model_path.exists():
        print(
            "Released prediction model not found. Run `python quick_test.py --download` "
            "or provide it with --model.",
            file=sys.stderr,
        )
        return 2
    if not input_path.exists():
        print(f"Quick-test input not found: {input_path}", file=sys.stderr)
        return 2

    model_code = root / "code" / "Albitron-TPH2O_V1.0_model.py"
    model_module = import_module(model_code, "albitron_model_quick_test")

    raw = pd.read_csv(input_path)
    pairs = model_module.build_pairs(raw, p_bound=model_module.P_BOUND)
    chemistry = model_module.chemistry_feature_df(pairs, clean_femg=True)
    equilibrium = model_module.eq_feature_df(pairs)

    bundle = joblib.load(model_path)
    predictions = model_module.predict_portable_bundle(
        bundle,
        chemistry,
        pairs[model_module.COL_REF].astype(str),
        equilibrium_features=equilibrium,
        head="natural",
    )

    required_columns = {"T_natural", "P_natural", "H2O_natural"}
    missing = sorted(required_columns.difference(predictions.columns))
    if missing:
        raise RuntimeError(f"Missing prediction columns: {missing}")
    values = predictions[list(required_columns)].to_numpy(float)
    if values.size == 0 or not np.isfinite(values).all():
        raise RuntimeError("The quick test produced non-finite T-P-H2O predictions")

    support_status = "not checked"
    if support_path.exists():
        support_code = root / "code" / "Albitron-TPH2O_V1.0_support.py"
        support_module = import_module(support_code, "albitron_support_quick_test")
        support_bundle = joblib.load(support_path)
        support_module.validate_portable_bundle(support_bundle)
        support_status = "loaded successfully"

    reference_status = "not available"
    if reference_path.exists():
        reference = pd.read_csv(reference_path)
        common = [
            column
            for column in ("T_natural", "P_natural", "H2O_natural")
            if column in reference.columns
        ]
        if common:
            n = min(len(predictions), len(reference))
            if np.allclose(
                predictions.loc[: n - 1, common].to_numpy(float),
                reference.loc[: n - 1, common].to_numpy(float),
                rtol=1e-6,
                atol=1e-7,
                equal_nan=True,
            ):
                reference_status = "matched"
            else:
                raise RuntimeError("Predictions do not match the archived quick-test reference")

    display = predictions[["T_natural", "P_natural", "H2O_natural"]].copy()
    display.columns = ["T_C", "P_MPa", "H2O_wt_pct"]

    print("Albitron-TPH2O V1.0 quick test PASSED")
    print(f"Rows predicted: {len(display)}")
    print(f"Support model: {support_status}")
    print(f"Archived reference: {reference_status}")
    print(display.round({"T_C": 2, "P_MPa": 2, "H2O_wt_pct": 3}).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
