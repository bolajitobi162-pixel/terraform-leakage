# Reproducibility artefact

Code and data for *"Too Good to Be True: Label Leakage, Organisational Overlap
and Feature Necessity in Learning-Based Terraform Misconfiguration Detection"*.

## Layout

```
code/
  data/        Derived dataset and label files (no third-party source code).
    dataset_features.csv    52,578 Terraform resources x 61 features + label (Checkov)
    train.csv  test.csv     Fixed organisation-grouped split
    manifest.json           The 802 source repository names
    repo_dates.csv          Per-repo last-push date (temporal analysis)
    tfsec_labels.csv         Trivy labels joined to the dataset (second-scanner analysis)
    llm_predictions.csv      Zero-shot Gemini predictions on 512 test resources
  src/         Collection, feature extraction, experiments and extension scripts.
  results/     All ext_*.csv result files and metadata.
```


## Environment

Two environments were used, and the released results reflect both:

- **Main experiments (RQ1-RQ3):** Python 3.13, scikit-learn 1.9.
- **Further analyses (second scanner, temporal, disagreement, LLM baseline):** Python 3.10, scikit-learn 1.7.2, pandas 2.3.3, numpy 2.2.6, matplotlib. Install with `pip install -r requirements.txt`.

The two environments agree on the corrected model to within a decimal point (0.909 vs 0.910 on the fixed split), so the version difference does not affect the conclusions.

External tools used to build the labels (not Python packages):

- **Checkov 3.3.8** for the primary labels (scanned July 2026).
- **Trivy 0.77.0** for the second-scanner analysis: `trivy config --misconfig-scanners terraform --format json <repo>`.
- **Google Gemini 3.5 Flash-Lite** (zero-shot) for the language-model baseline; the prompt is in `src/run_gemini.py`. The 512-resource sample was set by the free daily request quota.

## Reproducing the main results (RQ1-RQ3)

```
pip install -r requirements.txt
python src/experiments.py        # leakage, split protocols, baselines, ablation
python src/make_figures.py       # figures used in the paper
```

## Reproducing the four extension analyses

The extension drivers read `data/dataset_features.csv` (set `DATASET` to its path)
and write to `results/`.

```
# Option 1 - second scanner (needs tfsec_labels.csv, produced by build_trivy_labels.py)
python src/extensions.py --step second_scanner
# Option 2 - temporal split (needs repo_dates.csv, produced by fetch_dates.py)
python src/extensions.py --step temporal
# Option 3 - model vs scanner disagreement
python src/extensions.py --step disagreement
# Option 4 - LLM baseline (needs llm_predictions.csv, produced by run_gemini.py)
python src/extensions.py --step llm
```

Helper scripts used to build the inputs above:

- `fetch_dates.py` — queries the GitHub API for each repo's last-push date.
- `build_trivy_labels.py` — joins Trivy's per-resource findings to the dataset.
- `run_gemini.py` — calls the language model over the sampled resource blocks.
- `run_ss.py`, `run_temporal.py` — resumable runners used to fit the models within
  time limits; `extensions.py` reproduces the same numbers in one pass.

## Provenance

The dataset holds derived features, repository names and file paths only, not the
repositories' source code. Repositories were public GitHub projects (>= 5 stars,
HCL) at collection time. Code is released under the MIT licence (see `../LICENSE`);
the dataset under CC BY 4.0 (see `../DATA_LICENSE`).
