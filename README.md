# Albitron-TPH2O V1.0

Open-source Python code and calibration data for:

**Albitron: Joint T-P-H2O prediction from heterogeneous plagioclase-liquid experimental archives**

Albitron predicts temperature (T), pressure (P), and dissolved H2O from paired plagioclase-liquid major-element chemistry. The release includes grouped validation, study-held-out validation, an applicability analysis, and scripts for the paired ablation analyses reported with the model.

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

**https://doi.org/10.5281/zenodo.22183009**

The Zenodo release contains the trained prediction model, applicability model, Windows executable, archived outputs, and additional software files.

## Requirements

Python 3.10 or later is recommended. Install the required packages with:

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The Python workflow runs on a standard 64-bit computer. A GPU is not required. CatBoost CPU mode is used for the reproducible workflow. The packaged Windows executable on Zenodo is optional and is not required to run or reproduce the Python analyses.

## Quick test

The quick test downloads the released `models.zip` archive from Zenodo, extracts the released prediction model, and uses it to generate T-P-H2O predictions for a small example table.

Run:

```bash
python quick_test.py
```

On the first run, the script downloads `models.zip` from the permanent Zenodo release, extracts `Albitron-TPH2O_V1.0_model.joblib` and the support model when present, reads `data/quick_test_input.csv`, and predicts T, P, and H2O with the natural-sample configuration. The downloaded archive is cached locally for later runs.

A successful run ends with:

```text
Albitron-TPH2O V1.0 quick test PASSED
```

To download the archive again, run:

```bash
python quick_test.py --refresh
```

If `models.zip` has already been downloaded manually, it can be used directly:

```bash
python quick_test.py --archive /path/to/models.zip
```

The example rows are drawn from the calibration archive. Their experimental T, P, and H2O values are not used as model inputs during prediction. The quick test verifies that the released model can be downloaded, loaded, and used for prediction; it is not an independent evaluation of predictive performance.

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

## Reproduce the applicability analysis

After the prediction workflow has completed:

```bash
python code/Albitron-TPH2O_V1.0_support.py \
  --prediction-results results/prediction \
  --out results/support
```

The applicability analysis combines study-excluded chemical representation with target-specific disagreement among fitted model components. The High, Intermediate, and Low labels are empirical applicability strata. They are not confidence intervals or probabilities of correctness and do not alter the T, P, or H2O predictions.

## Reproduce paired ablations and additional analyses

After prediction and applicability results have been generated:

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

One prediction row represents one explicitly supplied plagioclase-liquid combination. The principal outputs are:

- temperature, T (deg C);
- pressure, P (MPa);
- dissolved H2O (wt.%);
- predicted An for the independent Delta-An diagnostic where requested;
- target-specific applicability information from the support workflow.

Natural-sample prediction does not require an experimental study label.

## License

The code is released under the MIT License. See `LICENSE`.

## Citation

Citation metadata are provided in `CITATION.cff`. Please cite the associated manuscript and the permanent Zenodo release when using the code or calibration archive.

## Contact

**Bowei Yang** - software author  
**Tong Hou** - corresponding author, China University of Geosciences (Beijing)  
E-mail: `thou@cugb.edu.cn`
