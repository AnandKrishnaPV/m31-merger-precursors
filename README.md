# A decade-long mid-infrared brightening and optical dust dimming of a luminous red supergiant in M31: a blind NEOWISE search for stellar-merger precursors

**Author:** Anand Krishna P V ([ORCID: 0009-0000-3166-3462](https://orcid.org/0009-0000-3166-3462))

Code, drift offsets, source metrics, completeness tables, and archival candidate light curves accompanying the manuscript.

## Repository layout

- `paper/`: LaTeX source (`main.tex`), bibliography (`refs.bib`), and compiled preview PDF (`preview_article_class.pdf`).
- `scripts/`: Data retrieval, calibration drift correction, selection, completeness injection, physical modelling, and figure generation scripts.
- `figures/`: Publication figures (PDF and PNG).
- `data/m31/`: M31 AllWISE sample (`allwise_psd.parquet`), NEOWISE source metrics (`source_metrics.parquet`, `source_metrics_corr.parquet`), per-epoch drift offsets (`drift_offsets.csv`), stage-1 candidate lists and vetting (`candidates_stage1*.csv`, `stage1_vetting.csv`), RSG comparison tables (`rsg_comparison*.csv`), and completeness/null-test outputs (`completeness.csv`, `completeness_thresholds.csv`, `null_tests.json`).
- `data/WISEA_J004648.83+420418.2/`: Archival NEOWISE, AllWISE, unTimely, ZTF, ALeRCE, Gaia DR3, 2MASS, PHAT, and HSCv3 tables, plus derived temperature, SED, and colour results (`j0046_physics_results.json`, `phat_summary.json`).
- `data/AT2025abao/`, `data/AT2019zhd/`, `data/M31LRN2015/`: Archival NEOWISE, AllWISE, unTimely, Gaia DR3, and ZTF light curves for known M31 luminous red novae.
- `data/filters/`: Cached SVO filter transmission curves (2MASS, Gaia DR3, ZTF) used by `scripts/j0046_physics.py`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduction steps

The full pipeline runs in the order below:

1. **Catalogue and NEOWISE-R retrieval** (reads IRSA public Parquet tables on AWS S3; raw partitions are excluded from git):
   - `python scripts/fetch_m31_allwise.py`
   - `python scripts/fetch_m31_neowise.py`
2. **Initial selection, drift correction, and rerun**:
   - `python scripts/select_risers.py`
   - `python scripts/drift_correction.py`
   - `python scripts/select_risers.py` (with drift-corrected visits)
3. **RSG comparison and completeness / null tests**:
   - `python scripts/rsg_comparison.py`
   - `python scripts/completeness.py`
4. **Candidate multi-wavelength light curves and archival checks**:
   - `python scripts/get_lightcurves.py`
   - `python scripts/get_untimely.py`
   - `python scripts/j0046_physics.py`
   - `python scripts/check_phat_j0046.py`
5. **Figures**:
   - `python scripts/plot_pipeline.py`
   - `python scripts/plot_candidate.py`

Because `data/m31/source_metrics_corr.parquet`, `data/m31/drift_offsets.csv`, `data/m31/completeness.csv`, and all candidate light curves are already included in this repository, `j0046_physics.py`, `check_phat_j0046.py`, `rsg_comparison.py`, `plot_pipeline.py`, and `plot_candidate.py` can be run directly without re-downloading the 323 MB raw NEOWISE S3 partitions.
