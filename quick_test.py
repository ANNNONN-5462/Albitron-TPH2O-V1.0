#!/usr/bin/env python3
"""Quick test for Albitron-TPH2O V1.0.

By default, the script downloads ``models.zip`` from the permanent Zenodo
release, extracts the released prediction model (and support model when
present), and predicts T, P, and H2O for the bundled example table.

The downloaded archive is cached locally so that later runs do not need to
repeat the download. Use ``--refresh`` to download the archive again.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ZENODO_RECORD_ID = "22183009"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ARCHIVE_NAME = "models.zip"
MODEL_NAME = "Albitron-TPH2O_V1.0_model.joblib"
SUPPORT_NAME = "Albitron-TPH2O_V1.0_support.joblib"
USER_AGENT = "Albitron-TPH2O/1.0"


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def zenodo_archive_url() -> str:
    request = urllib.request.Request(ZENODO_API, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            record = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Could not access the Zenodo release. Check the internet connection "
            "or use --archive with a local models.zip file."
        ) from exc

    for item in record.get("files", []):
        name = item.get("key") or item.get("filename")
        if name != ARCHIVE_NAME:
            continue
        links = item.get("links", {})
        url = links.get("self") or links.get("download")
        if url:
            return str(url)

    available = sorted(
        str(item.get("key") or item.get("filename"))
        for item in record.get("files", [])
        if item.get("key") or item.get("filename")
    )
    raise FileNotFoundError(
        f"{ARCHIVE_NAME} was not found in the Zenodo release. "
        f"Available files: {available}"
    )


def download_archive(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if temporary.exists():
        temporary.unlink()

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading {ARCHIVE_NAME} from Zenodo ...")
    try:
        with urllib.request.urlopen(request, timeout=300) as response, temporary.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    except urllib.error.URLError as exc:
        if temporary.exists():
            temporary.unlink()
        raise RuntimeError(
            "The Zenodo archive download failed. Check the internet connection "
            "or use --archive with a local models.zip file."
        ) from exc

    temporary.replace(destination)
    print(f"Saved archive to {destination}")


def extract_from_archive(archive: Path, target_name: str, destination: Path) -> bool:
    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Not a valid ZIP archive: {archive}")

    with zipfile.ZipFile(archive) as zf:
        matches = [member for member in zf.namelist() if Path(member).name == target_name]
        if not matches:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(matches[0]) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return True


def prepare_models(root: Path, args: argparse.Namespace) -> tuple[Path, Path | None]:
    """Return paths to the released prediction and support models."""
    if args.model is not None:
        model_path = args.model.expanduser().resolve()
        support_path = args.support.expanduser().resolve() if args.support else None
        if not model_path.exists():
            raise FileNotFoundError(f"Prediction model not found: {model_path}")
        if support_path is not None and not support_path.exists():
            raise FileNotFoundError(f"Support model not found: {support_path}")
        return model_path, support_path

    cache_dir = root / ".albitron_cache"
    archive_path = (
        args.archive.expanduser().resolve()
        if args.archive is not None
        else cache_dir / ARCHIVE_NAME
    )

    if args.archive is not None:
        if not archive_path.exists():
            raise FileNotFoundError(f"Model archive not found: {archive_path}")
        print(f"Using local model archive: {archive_path}")
    else:
        if args.refresh and archive_path.exists():
            archive_path.unlink()
        if not archive_path.exists():
            download_archive(zenodo_archive_url(), archive_path)
        else:
            print(f"Using cached model archive: {archive_path}")

    extracted_dir = cache_dir / "models"
    model_path = extracted_dir / MODEL_NAME
    support_path = extracted_dir / SUPPORT_NAME

    if args.refresh:
        if model_path.exists():
            model_path.unlink()
        if support_path.exists():
            support_path.unlink()

    if not model_path.exists():
        if not extract_from_archive(archive_path, MODEL_NAME, model_path):
            raise FileNotFoundError(f"{MODEL_NAME} was not found in {archive_path.name}")

    if not support_path.exists():
        if not extract_from_archive(archive_path, SUPPORT_NAME, support_path):
            support_path = None

    return model_path, support_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Use a local models.zip instead of downloading it from Zenodo",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download models.zip again and refresh extracted model files",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Use a local prediction-model joblib instead of the Zenodo archive",
    )
    parser.add_argument(
        "--support",
        type=Path,
        default=None,
        help="Optional local support-model joblib used with --model",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Quick-test input CSV (default: data/quick_test_input.csv)",
    )
    return parser.parse_args()


def run_test(root: Path, args: argparse.Namespace) -> int:
    model_path, support_path = prepare_models(root, args)
    input_path = (args.input or root / "data" / "quick_test_input.csv").resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Quick-test input not found: {input_path}")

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

    required_columns = ["T_natural", "P_natural", "H2O_natural"]
    missing = [column for column in required_columns if column not in predictions.columns]
    if missing:
        raise RuntimeError(f"Missing prediction columns: {missing}")

    values = predictions[required_columns].to_numpy(float)
    if values.size == 0 or not np.isfinite(values).all():
        raise RuntimeError("The quick test produced non-finite T-P-H2O predictions")

    support_status = "not included in archive"
    if support_path is not None and support_path.exists():
        support_code = root / "code" / "Albitron-TPH2O_V1.0_support.py"
        support_module = import_module(support_code, "albitron_support_quick_test")
        support_bundle = joblib.load(support_path)
        support_module.validate_portable_bundle(support_bundle)
        support_status = "loaded successfully"

    display = predictions[required_columns].copy()
    display.columns = ["T_C", "P_MPa", "H2O_wt_pct"]

    print("Albitron-TPH2O V1.0 quick test PASSED")
    print(f"Rows predicted: {len(display)}")
    print(f"Support model: {support_status}")
    print(display.round({"T_C": 2, "P_MPa": 2, "H2O_wt_pct": 3}).to_string(index=False))
    return 0


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    try:
        return run_test(root, args)
    except Exception as exc:
        print(f"Albitron-TPH2O quick test FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
