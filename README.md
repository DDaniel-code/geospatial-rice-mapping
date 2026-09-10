# Geospatial Rice Mapping

A team project investigating rice-field classification from paired Sentinel-1 radar and Sentinel-2 optical imagery in support of regional food-security analysis.

The deep-learning path uses two EfficientNet-B0 encoders, channel attention, and late feature fusion. Companion notebooks cover Google Earth Engine data preparation and classical machine-learning baselines.

## Project structure

```text
Google Earth Engine ──> paired Sentinel-1 / Sentinel-2 image chips
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                   │
            EfficientNet-B0                      EfficientNet-B0
            radar stream                         optical stream
                    │                                   │
             channel attention                    channel attention
                    └─────────────────┬─────────────────┘
                                      │
                               late fusion + MLP
                                      │
                                rice / non-rice
```

## Contributions

This repository is a DATA 520 Team 4 project. Commit history attributes the main components as follows:

- **Zhiyuan (Daniel) Yang:** dual-stream CNN pipeline and experiment artifacts
- **Andrew Stepanian:** XGBoost, random forest, and logistic-regression notebook
- **Barrett White:** Google Earth Engine analysis notebook

The project should be read as collaborative work, not as a single-author system.

## Technical approach

- Paired radar and optical image inputs are transformed consistently.
- Separate EfficientNet-B0 encoders extract modality-specific features.
- Channel-attention modules reweight each stream before late fusion.
- A fully connected classifier predicts rice versus non-rice.
- The training entry point uses a seeded 80/20 split and deterministic validation transforms.

## Results and limitations

The original experiment log records 640 training and 160 validation samples. Although one run reported `0.7438` validation accuracy, its confusion matrix shows a degenerate majority-class solution that predicted every example as rice. That figure is therefore retained as a diagnostic artifact, not presented as model performance.

The frozen-backbone experiment peaked at `0.5368` validation accuracy. The available artifacts do not establish a reliable generalization result; class balance, geographic splitting, and external validation remain necessary next steps.

Original logs, learning curves, architecture sketch, and confusion matrices are retained under [`results/historical/`](results/historical/).

## Run the CNN experiment

The imagery and CSV data are not included in the repository. The CSV must contain an `is_rice` or `label` column and may contain a `year` column. Images are matched using `<label>_<year>_<row>.jpg` or `<label>_<row>.jpg`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.train \
  --csv /path/to/labels.csv \
  --s1-dir /path/to/sentinel-1 \
  --s2-dir /path/to/sentinel-2
```

Use `--freeze-backbone` for the frozen-encoder variant and `--no-pretrained` to avoid downloading ImageNet weights. Missing CSVs, directories, or paired images fail with an explicit error instead of generating placeholder inputs.

## Repository map

```text
src/                                  Maintained dataset, model, and training code
notebooks/earth-engine-data-pipeline.ipynb
notebooks/classical-baselines.ipynb
results/historical/                   Original logs and visual diagnostics
archived_experiments/                 Superseded frozen-training scripts
tests/                                Dataset and model smoke tests
```

No dataset, checkpoints, or new performance claims were added during this cleanup.
