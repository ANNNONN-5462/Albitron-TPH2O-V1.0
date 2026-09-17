#!/usr/bin/env python3
"""Quick test for Albitron-TPH2O V1.0.

By default, the script downloads ``models.zip`` from the permanent Zenodo
release, verifies the download against the Zenodo file metadata, extracts the
released prediction model (and support model when present), and predicts T, P,
and H2O for the bundled example table.

The downloaded archive is cached locally so that later runs do not need to
repeat the download. If the quick-test input or required Albitron source files
are not present locally, the script downloads them from the public GitHub
repository. The model archive, extracted model files, source files, quick-test
input, and prediction output are all kept together under ``.albitron_cache``.
Use ``--refresh`` to download and verify fresh copies.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import joblib
import numpy as np
import pandas as pd

ZENODO_RECORD_ID = "22183009"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
ARCHIVE_NAME = "models.zip"
INPUT_NAME = "quick_test_input.csv"
OUTPUT_NAME = "quick_test_predictions.csv"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/ANNNONN-5462/Albitron-TPH2O-V1.0/main"
MODEL_NAME = "Albitron-TPH2O_V1.0_model.joblib"
SUPPORT_NAME = "Albitron-TPH2O_V1.0_support.joblib"
MODEL_CODE_NAME = "Albitron-TPH2O_V1.0_model.py"
SUPPORT_CODE_NAME = "Albitron-TPH2O_V1.0_support.py"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0 Safari/537.36 "
    "Albitron-TPH2O/1.0"
)
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
DOWNLOAD_ATTEMPTS = 3
DOWNLOAD_TIMEOUT = 300


@dataclass(frozen=True)
class ArchiveInfo:
    urls: tuple[str, ...]
    size: int | None
    md5: str | None


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _normalize_md5(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if ":" in text:
        algorithm, digest = text.split(":", 1)
        if algorithm.lower() != "md5":
            return None
    else:
        digest = text
    digest = digest.strip().lower()
    if len(digest) != 32 or any(ch not in "0123456789abcdef" for ch in digest):
        return None
    return digest


def _format_bytes(value: float) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(value)
    for unit in units:
        if abs(size) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{size:.0f} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def _print_progress(downloaded: int, total: int | None, started: float) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    speed = downloaded / elapsed
    if total and total > 0:
        fraction = min(downloaded / total, 1.0)
        width = 28
        filled = int(round(width * fraction))
        bar = "#" * filled + "-" * (width - filled)
        text = (
            f"\rDownloading {ARCHIVE_NAME} [{bar}] {fraction * 100:6.2f}%  "
            f"{_format_bytes(downloaded)}/{_format_bytes(total)}  "
            f"{_format_bytes(speed)}/s"
        )
    else:
        text = (
            f"\rDownloading {ARCHIVE_NAME}  {_format_bytes(downloaded)}  "
            f"{_format_bytes(speed)}/s"
        )
    sys.stdout.write(text)
    sys.stdout.flush()


def zenodo_archive_info() -> ArchiveInfo:
    """Return the public Zenodo URL, expected size, and MD5 for models.zip."""
    request = urllib.request.Request(ZENODO_API, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            record = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Could not access the Zenodo release metadata. Check the internet "
            "connection or use --archive with a local models.zip file."
        ) from exc

    for item in record.get("files", []):
        name = item.get("key") or item.get("filename")
        if name != ARCHIVE_NAME:
            continue

        links = item.get("links", {})
        public_download = (
            f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/"
            f"{quote(ARCHIVE_NAME)}?download=1"
        )
        public_plain = (
            f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/"
            f"{quote(ARCHIVE_NAME)}"
        )
        candidate_urls = [public_download, public_plain]
        for key in ("content", "download", "self"):
            value = links.get(key)
            if value and value not in candidate_urls:
                candidate_urls.append(str(value))

        raw_size = item.get("size")
        if raw_size is None:
            raw_size = item.get("filesize")
        try:
            size = int(raw_size) if raw_size is not None else None
        except (TypeError, ValueError):
            size = None

        md5 = _normalize_md5(item.get("checksum"))
        return ArchiveInfo(urls=tuple(candidate_urls), size=size, md5=md5)

    available = sorted(
        str(item.get("key") or item.get("filename"))
        for item in record.get("files", [])
        if item.get("key") or item.get("filename")
    )
    raise FileNotFoundError(
        f"{ARCHIVE_NAME} was not found in the Zenodo release. "
        f"Available files: {available}"
    )


def _calculate_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(DOWNLOAD_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_archive(
    archive: Path,
    expected_size: int | None = None,
    expected_md5: str | None = None,
    *,
    verbose: bool = True,
) -> None:
    """Verify archive size/checksum when available and confirm ZIP contents."""
    if not archive.exists():
        raise FileNotFoundError(f"Archive not found: {archive}")

    actual_size = archive.stat().st_size
    if expected_size is not None:
        if actual_size != expected_size:
            raise RuntimeError(
                f"Downloaded size mismatch: expected {_format_bytes(expected_size)}, "
                f"got {_format_bytes(actual_size)}"
            )
        if verbose:
            print(f"File size verified: PASS ({_format_bytes(actual_size)})")
    elif verbose:
        print(f"Archive size: {_format_bytes(actual_size)}")

    if expected_md5 is not None:
        if verbose:
            print("Verifying MD5 checksum ...", end=" ", flush=True)
        actual_md5 = _calculate_md5(archive)
        if actual_md5 != expected_md5:
            if verbose:
                print("FAILED")
            raise RuntimeError(
                f"MD5 mismatch: expected {expected_md5}, got {actual_md5}"
            )
        if verbose:
            print("PASS")

    if not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Not a valid ZIP archive: {archive}")

    try:
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            if not any(Path(member).name == MODEL_NAME for member in names):
                raise RuntimeError(f"{MODEL_NAME} was not found in {archive.name}")
    except zipfile.BadZipFile as exc:
        raise RuntimeError(f"Not a valid ZIP archive: {archive}") from exc

    if verbose:
        print("ZIP structure verified: PASS")
        print(f"Prediction model found: PASS ({MODEL_NAME})")


def _download_request(url: str) -> urllib.request.Request:
    """Build a browser-compatible request for a public Zenodo file."""
    return urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": f"https://zenodo.org/records/{ZENODO_RECORD_ID}",
            "Cache-Control": "no-cache",
        },
    )


def download_archive(info: ArchiveInfo, destination: Path) -> None:
    """Download, verify, and atomically install the Zenodo model archive."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")

    last_error: Exception | None = None
    urls = info.urls or (
        f"https://zenodo.org/records/{ZENODO_RECORD_ID}/files/{quote(ARCHIVE_NAME)}?download=1",
    )

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        if temporary.exists():
            temporary.unlink()

        print(f"Downloading {ARCHIVE_NAME} from Zenodo (attempt {attempt}/{DOWNLOAD_ATTEMPTS})")
        if info.size is not None:
            print(f"Expected size: {_format_bytes(info.size)}")
        if info.md5 is not None:
            print(f"Expected MD5: {info.md5}")

        for url_index, url in enumerate(urls, start=1):
            downloaded = 0
            started = time.monotonic()
            last_update = 0.0

            try:
                if len(urls) > 1:
                    print(f"Download endpoint {url_index}/{len(urls)}: {url}")

                request = _download_request(url)
                with urllib.request.urlopen(
                    request, timeout=DOWNLOAD_TIMEOUT
                ) as response, temporary.open("wb") as handle:
                    header_length = response.headers.get("Content-Length")
                    try:
                        header_size = int(header_length) if header_length else None
                    except (TypeError, ValueError):
                        header_size = None
                    total = info.size or header_size

                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)

                        now = time.monotonic()
                        if now - last_update >= 0.15:
                            _print_progress(downloaded, total, started)
                            last_update = now

                    _print_progress(downloaded, total, started)
                    print()

                verify_archive(
                    temporary,
                    expected_size=info.size,
                    expected_md5=info.md5,
                    verbose=True,
                )
                temporary.replace(destination)
                print(f"Saved verified archive to {destination}")
                return

            except KeyboardInterrupt:
                if temporary.exists():
                    temporary.unlink()
                print("\nDownload cancelled by user.", file=sys.stderr)
                raise
            except urllib.error.HTTPError as exc:
                last_error = exc
                if temporary.exists():
                    temporary.unlink()
                if exc.code == 406:
                    print(
                        "Zenodo returned HTTP 406 for this endpoint; "
                        "trying the next public download endpoint.",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"Zenodo returned HTTP {exc.code} for this endpoint: {exc.reason}",
                        file=sys.stderr,
                    )
            except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
                last_error = exc
                if temporary.exists():
                    temporary.unlink()
                print(f"Download endpoint failed: {exc}", file=sys.stderr)

        if attempt < DOWNLOAD_ATTEMPTS:
            wait_seconds = 2 * attempt
            print(f"All download endpoints failed. Retrying in {wait_seconds} seconds ...")
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"Could not download a complete, verified {ARCHIVE_NAME} after "
        f"{DOWNLOAD_ATTEMPTS} attempts. Last error: {last_error}. "
        "You can download models.zip manually from the Zenodo record and run "
        "this script with --archive PATH_TO_MODELS_ZIP."
    )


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

    cache_dir = _runtime_dir(root)
    archive_path = (
        args.archive.expanduser().resolve()
        if args.archive is not None
        else cache_dir / ARCHIVE_NAME
    )

    if args.archive is not None:
        if not archive_path.exists():
            raise FileNotFoundError(f"Model archive not found: {archive_path}")
        print(f"Using local model archive: {archive_path}")
        verify_archive(archive_path, verbose=True)
    else:
        if args.refresh and archive_path.exists():
            archive_path.unlink()

        info: ArchiveInfo | None = None
        if archive_path.exists():
            # If Zenodo metadata is reachable, verify cached bytes against the
            # published size and MD5. If it is not reachable, still perform a
            # local ZIP/model-structure check so an already valid cache remains usable.
            try:
                info = zenodo_archive_info()
            except Exception:
                info = None

            try:
                verify_archive(
                    archive_path,
                    expected_size=info.size if info else None,
                    expected_md5=info.md5 if info else None,
                    verbose=False,
                )
                print(f"Using verified cached model archive: {archive_path}")
            except Exception as exc:
                print(f"Cached archive is invalid and will be replaced: {exc}")
                archive_path.unlink(missing_ok=True)

        if not archive_path.exists():
            if info is None:
                info = zenodo_archive_info()
            download_archive(info, archive_path)

    # Keep extracted model files in the same runtime directory as the archive,
    # input table, source files, and output table.
    model_path = cache_dir / MODEL_NAME
    support_path = cache_dir / SUPPORT_NAME

    if args.refresh:
        model_path.unlink(missing_ok=True)
        support_path.unlink(missing_ok=True)
        legacy_models_dir = cache_dir / "models"
        if legacy_models_dir.exists() and legacy_models_dir.is_dir():
            shutil.rmtree(legacy_models_dir, ignore_errors=True)

    if not model_path.exists():
        if not extract_from_archive(archive_path, MODEL_NAME, model_path):
            raise FileNotFoundError(f"{MODEL_NAME} was not found in {archive_path.name}")

    if not support_path.exists():
        if not extract_from_archive(archive_path, SUPPORT_NAME, support_path):
            support_path = None

    return model_path, support_path



def _runtime_dir(root: Path) -> Path:
    return root / ".albitron_cache"


def _download_small_file(urls: tuple[str, ...], destination: Path, label: str) -> None:
    """Download a small public file with endpoint fallback and atomic install."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None

    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        for url_index, url in enumerate(urls, start=1):
            temporary.unlink(missing_ok=True)
            try:
                print(
                    f"Downloading {label} "
                    f"(attempt {attempt}/{DOWNLOAD_ATTEMPTS}, endpoint {url_index}/{len(urls)})"
                )
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Accept": "*/*",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Cache-Control": "no-cache",
                    },
                )
                with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=DOWNLOAD_CHUNK_SIZE)

                if temporary.stat().st_size == 0:
                    raise RuntimeError(f"Downloaded {label} is empty")

                # Guard against an HTML error page being saved as CSV.
                if destination.suffix.lower() == ".csv":
                    prefix = temporary.read_bytes()[:512].lstrip().lower()
                    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html"):
                        raise RuntimeError(f"Downloaded {label} is an HTML response, not a CSV file")

                temporary.replace(destination)
                print(f"Saved {label} to {destination}")
                return
            except KeyboardInterrupt:
                temporary.unlink(missing_ok=True)
                raise
            except Exception as exc:
                last_error = exc
                temporary.unlink(missing_ok=True)
                print(f"{label} download endpoint failed: {exc}", file=sys.stderr)

        if attempt < DOWNLOAD_ATTEMPTS:
            wait_seconds = 2 * attempt
            print(f"All {label} download endpoints failed. Retrying in {wait_seconds} seconds ...")
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"Could not download {label} after {DOWNLOAD_ATTEMPTS} attempts. "
        f"Last error: {last_error}"
    )


def prepare_input(root: Path, args: argparse.Namespace) -> Path:
    """Return a local quick-test input, downloading it when needed."""
    if args.input is not None:
        input_path = args.input.expanduser().resolve()
        if not input_path.exists():
            raise FileNotFoundError(f"Quick-test input not found: {input_path}")
        print(f"Using local quick-test input: {input_path}")
        return input_path

    runtime_dir = _runtime_dir(root)
    cached_input = runtime_dir / INPUT_NAME
    bundled_input = root / "data" / INPUT_NAME

    if args.refresh:
        cached_input.unlink(missing_ok=True)

    if cached_input.exists():
        print(f"Using cached quick-test input: {cached_input}")
        return cached_input

    # If the repository copy is present, copy it into the common runtime directory
    # so model, input, and output remain together. Otherwise fetch the public file.
    if bundled_input.exists():
        runtime_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundled_input, cached_input)
        print(f"Copied quick-test input to {cached_input}")
        return cached_input

    urls = (
        f"{GITHUB_RAW_BASE}/data/{quote(INPUT_NAME)}",
        "https://github.com/ANNNONN-5462/Albitron-TPH2O-V1.0/"
        f"raw/refs/heads/main/data/{quote(INPUT_NAME)}",
    )
    _download_small_file(urls, cached_input, INPUT_NAME)
    return cached_input


def _validate_python_source(path: Path, label: str) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"{label} is missing or empty: {path}")
    prefix = path.read_bytes()[:512].lstrip().lower()
    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html"):
        raise RuntimeError(f"{label} is an HTML response, not Python source")
    try:
        source = path.read_text(encoding="utf-8")
        compile(source, str(path), "exec")
    except Exception as exc:
        raise RuntimeError(f"{label} is not valid Python source: {exc}") from exc


def _prepare_source_file(
    root: Path,
    args: argparse.Namespace,
    filename: str,
) -> Path:
    """Stage one required public source file in the common runtime directory."""
    runtime_dir = _runtime_dir(root)
    cached = runtime_dir / filename
    bundled = root / "code" / filename

    if args.refresh:
        cached.unlink(missing_ok=True)

    if cached.exists():
        try:
            _validate_python_source(cached, filename)
            print(f"Using cached source file: {cached}")
            return cached
        except Exception as exc:
            print(f"Cached source file is invalid and will be replaced: {exc}")
            cached.unlink(missing_ok=True)

    if bundled.exists():
        runtime_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundled, cached)
        _validate_python_source(cached, filename)
        print(f"Copied source file to {cached}")
        return cached

    urls = (
        f"{GITHUB_RAW_BASE}/code/{quote(filename)}",
        "https://github.com/ANNNONN-5462/Albitron-TPH2O-V1.0/"
        f"raw/refs/heads/main/code/{quote(filename)}",
    )
    _download_small_file(urls, cached, filename)
    _validate_python_source(cached, filename)
    return cached


def prepare_source_files(root: Path, args: argparse.Namespace) -> tuple[Path, Path]:
    """Prepare the source files required by the functional quick test."""
    model_code = _prepare_source_file(root, args, MODEL_CODE_NAME)
    support_code = _prepare_source_file(root, args, SUPPORT_CODE_NAME)
    return model_code, support_code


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
        help=(
            "Refresh the downloaded model archive, extracted models, source files, "
            "and quick-test input"
        ),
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
        help=(
            "Use a local quick-test input CSV. By default the script uses the "
            "repository copy when present or downloads it from GitHub."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Prediction CSV output path (default: .albitron_cache/"
            f"{OUTPUT_NAME})"
        ),
    )
    return parser.parse_args()


def run_test(root: Path, args: argparse.Namespace) -> int:
    runtime_dir = _runtime_dir(root)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    model_path, support_path = prepare_models(root, args)
    input_path = prepare_input(root, args)
    model_code, support_code = prepare_source_files(root, args)
    output_path = (args.output.expanduser().resolve() if args.output else runtime_dir / OUTPUT_NAME)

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
        support_module = import_module(support_code, "albitron_support_quick_test")
        support_bundle = joblib.load(support_path)
        support_module.validate_portable_bundle(support_bundle)
        support_status = "loaded successfully"

    display = predictions[required_columns].copy()
    display.columns = ["T_C", "P_MPa", "H2O_wt_pct"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    display.to_csv(output_path, index=False)

    print("Albitron-TPH2O V1.0 quick test PASSED")
    print(f"Rows predicted: {len(display)}")
    print(f"Support model: {support_status}")
    print(f"Runtime directory: {runtime_dir}")
    print(f"Input: {input_path}")
    print(f"Prediction model: {model_path}")
    print(f"Model source: {model_code}")
    print(f"Support source: {support_code}")
    print(f"Output: {output_path}")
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

