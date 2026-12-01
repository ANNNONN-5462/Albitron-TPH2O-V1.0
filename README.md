# Albitron-TPH2O V1.0

Open-source Python code and calibration data for:

**How reliable are magmatic temperature, pressure, and water estimates from plagioclase--liquid chemistry?**

Albitron predicts temperature (T), pressure (P), and dissolved H2O from paired plagioclase-liquid major-element chemistry. The release includes grouped validation, study-held-out validation, a target-specific support/applicability analysis, and scripts for the paired ablation analyses reported with the model.

## Repository contents

```text
Albitron-TPH2O/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── quick_test.py
├── code/
│   ├── Albitron-TPH2O_V1.0_model.py
│   ├── Albitron-TPH2O_V1.0_support.py
│   └── Albitron-TPH2O_V1.0_reproducibility.py
└── data/
    ├── Table_SS1_calibration_database.csv
    └── quick_test_input.csv
```

Large release files are stored at Zenodo rather than in this repository:

https://doi.org/10.5281/zenodo.22183009

The Zenodo release contains the trained prediction and support models, the Windows executable, archived outputs, and additional software files associated with Albitron-TPH2O V1.0.

## Requirements

Python 3.10 or later is recommended. Install the required packages with:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Python workflow runs on a standard 64-bit computer. A GPU is not required. CatBoost CPU mode is used for the reproducible workflow. The packaged Windows executable on Zenodo is optional and is not required to run or reproduce the Python analyses.

## Quick test

The quick test provides a self-contained functional check of the released Albitron-TPH2O V1.0 prediction workflow. It can be run from a complete repository clone or as a standalone `quick_test.py` file.

Run:

```bash
python quick_test.py
```

On the first run, the script creates a local `.albitron_cache` directory and prepares the files required for the test. The released `models.zip` archive is downloaded from the permanent Zenodo record with download progress displayed in the terminal. The downloaded archive is checked against the Zenodo file metadata for file size and MD5 checksum and is also tested for ZIP integrity before use.

The released prediction model and support model, when present in the archive, are extracted into the same runtime directory. The quick-test input table and the required Albitron model and support source files are copied from the local repository when available; otherwise, they are downloaded automatically from the public GitHub repository.

The script then runs the released natural-sample prediction workflow and writes the resulting T-P-H2O predictions to:

```text
.albitron_cache/quick_test_predictions.csv
```

All runtime files used by the quick test are kept together under:

```text
.albitron_cache/
```

A typical runtime directory contains:

```text
.albitron_cache/
├── models.zip
├── Albitron-TPH2O_V1.0_model.joblib
├── Albitron-TPH2O_V1.0_support.joblib
├── Albitron-TPH2O_V1.0_model.py
├── Albitron-TPH2O_V1.0_support.py
├── quick_test_input.csv
└── quick_test_predictions.csv
```

A successful run ends with:

```text
Albitron-TPH2O V1.0 quick test PASSED
```

To download and verify fresh copies of the model archive, extracted models, source files, and quick-test input, run:

```bash
python quick_test.py --refresh
```

If `models.zip` has already been downloaded manually, it can be supplied directly:

```bash
python quick_test.py --archive /path/to/models.zip
```

A local prediction-model joblib can also be supplied directly:

```bash
python quick_test.py --model /path/to/Albitron-TPH2O_V1.0_model.joblib
```

An optional local support-model joblib can be supplied together with `--model`:

```bash
python quick_test.py \
  --model /path/to/Albitron-TPH2O_V1.0_model.joblib \
  --support /path/to/Albitron-TPH2O_V1.0_support.joblib
```

Alternative input and output paths can be supplied with `--input` and `--output`. The full command-line interface is shown by:

```bash
python quick_test.py --help
```

The example rows are drawn from the calibration archive. Their experimental T, P, and H2O target values are not used as model inputs during prediction. The quick test verifies that the released software components can be obtained, checked, loaded, and used to generate finite T-P-H2O predictions. It is a functional software check rather than an independent evaluation of predictive performance.

## Calibration data

`data/Table_SS1_calibration_database.csv` contains 1,352 experimental plagioclase-liquid pairs from 124 studies used for model development and validation.

The paired major-element fields include SiO2, TiO2, Al2O3, FeOt, MgO, CaO, Na2O, and K2O for both liquid and plagioclase. Reported analytical totals are retained because totals and deficits are explicit predictors. Input analyses should therefore not be externally renormalized to 100%; compositional closure required for CLR features is performed within the code.

## Reproduce model training and validation

Run the complete prediction and validation workflow with:

```bash
python code/Albitron-TPH2O_V1.0_model.py \
  --data data/Table_SS1_calibration_database.csv \
  --out results/prediction \
  --profile full \
  --cat-device cpu
```

This command performs the grouped validation analyses implemented in the released model script and exports the trained prediction bundle.

A shorter code-path check is available with `--profile quick`; it is not a substitute for the full validation results reported in the manuscript.

## Reproduce the support and applicability analysis

After the prediction workflow has completed:

```bash
python code/Albitron-TPH2O_V1.0_support.py \
  --prediction-results results/prediction \
  --out results/support
```

The support module combines study-excluded chemical representation with target-specific disagreement among fitted model components. High, Intermediate, and Low are empirical applicability strata. They are not confidence intervals or probabilities of correctness and do not alter the T, P, or H2O predictions.

## Reproduce paired ablations and additional analyses

After prediction and support results have been generated:

```bash
python code/Albitron-TPH2O_V1.0_reproducibility.py \
  --prediction-results results/prediction \
  --support-results results/support \
  --data data/Table_SS1_calibration_database.csv \
  --model-code code/Albitron-TPH2O_V1.0_model.py \
  --out results/reproducibility \
  --mode all \
  --analysis-profile full
```

The complete numerical outputs used for the manuscript and the natural-application prediction tables are archived in the Zenodo release.

## Input and output

One prediction row represents one explicitly supplied plagioclase-liquid combination. The model does not infer whether a supplied natural plagioclase and liquid constitute a petrographically linked pair.

The principal outputs are:

- temperature, T (deg C);
- pressure, P (MPa);
- dissolved H2O (wt.%);
- predicted An for the independent Delta-An diagnostic where requested;
- target-specific support/applicability information from the support workflow.

Natural-sample prediction does not require an experimental study label.

## License

The code is released under the MIT License. See `LICENSE`.

## Citation

Citation metadata are provided in `CITATION.cff`. Please cite the associated manuscript and the permanent Zenodo release when using the code or calibration archive.

Permanent archive:

https://doi.org/10.5281/zenodo.22183009

## Contact

Bowei Yang - software author  
E-mail: `ybw5771@gmail.com`
