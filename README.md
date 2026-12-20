# Wellbore Curve Tracing

**Turning scanned paper well logs back into usable data with computer vision.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-geometry-5C3EE8?logo=opencv&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-charts-3F4F75?logo=plotly&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-2×%20T4-76B900?logo=nvidia&logoColor=white)

Energy companies hold decades of well logs that exist only as scanned paper: images up to **150,000 px tall**, with up
to 20 crossing measurement curves drawn over grids and labels. This project reads those scans and returns every curve as
a clean polyline that analysis software can use.

| | |
|---|---|
| **Result** | **0.714** Curve-PQ on 1,000 unseen wells, up **79%** from the first version (0.40) |
| **Scale** | 2,750 training wells; 1,000 test scans (12.9 GB) processed end to end |
| **Model** | U-Net (ResNet34 encoder, 24M parameters) predicting pixels plus a per-pixel "which curve" code |
| **Speed-up** | Saved model outputs 17× smaller with no score loss, so new settings are tested in minutes, not GPU hours |

![Score by version](docs/img/progress.png)

## Why it's hard

- **Curves cross.** Two curves that touch are easy to merge into one, and a merge is scored as a miss.
- **Curves break.** Dashed and dotted curves, grid lines and text cut every curve into fragments.
- **The images are enormous.** One scan can be ~1,500 × 150,000 px, far beyond what fits on a GPU at once.
- **Strict scoring.** The scan is cut into 1,600-row windows. Each predicted curve must match one true curve within
  4 px (F ≥ 0.5), and both missed and invented curves cost points.

## How it works

```mermaid
flowchart LR
    A[Scanned log<br/>TIFF, up to 150k px tall] --> B[Tile 1,024 px<br/>+ mirrored copy]
    B --> C[U-Net<br/>ResNet34 encoder]
    C --> D[Curve probability<br/>per pixel]
    C --> E[4-D identity code<br/>per pixel]
    D --> F[Curve builder<br/>per 1,600-row window]
    E --> F
    F --> G[Mean-shift clustering<br/>separates crossing curves]
    G --> H[Trace, drop short pieces,<br/>stitch across windows]
    H --> I[Polylines<br/>x, y points]
```

1. **Pixel model.** A U-Net is trained to answer two questions for every pixel:
   - *Is this pixel on a curve?*
   - *Which curve is it on?*

   The second answer is a 4-number code trained with a discriminative loss. Pixels of the same curve get nearby codes,
   and different curves get distant ones, even where they cross.
2. **Curve builder.**
   - Keep confident pixels (probability > 0.8).
   - Group them by their code with a custom binned mean shift, about 50× faster than scikit-learn's.
   - Thin each group to a chain.
   - Drop fragments under 1,500 px.
   - Stitch pieces across windows.
3. **Mirror averaging.** The prediction is averaged with one made on the left-right mirrored scan. Together with the
   new builder reaching every well, this took the score on unseen wells from 0.689 to 0.713.

## Experiments that mattered

![Builder tuning](docs/img/tuning.png)

- **The builder was the bottleneck, not the model.** Even perfect pixel masks scored only ~0.5 with a naive builder.
  The biggest jumps came from how pixels become curves, not from a bigger network.
- **Validation can mislead.** 30 validation wells favoured clustering width 1.2; on 1,000 unseen wells 1.35 won and
  1.2 lost. I now treat small-sample tuning as a hint, not a decision.
- **Reproducibility is a feature.** The same code on a laptop and in the cloud disagreed on ~12% of points because of
  OpenCV versions. Re-running the builder in the cloud environment reproduced earlier results exactly (24 of 24 wells),
  which made comparisons trustworthy again.
- **Bigger isn't automatically better.** A ResNet50 trained on twice the wells, in the same time budget, validated
  worse (0.568 vs 0.592) and was not shipped.

## Engineering

- **GPU jobs** (`jobs/`): the test set is split into 2 shards that run in parallel on Kaggle's free T4 GPUs. Each job
  checkpoints every 64 wells, so a time limit never loses finished work.
- **Fast rebuild loop** (`src/rebuild.py`, `src/compact_maps.py`): the model's outputs are stored compactly
  (17× smaller: 6.5 GB → 0.39 GB for 30 wells). Any builder change then reruns on all wells on a CPU, cached per well.
- **Limit checks:** every output file is validated against format limits (≤ 300 curves per well, ≤ 2M px per curve,
  ≤ 5M points per well) before use.

## Repository

| Path | What |
|---|---|
| `src/tracer6.py`, `src/tracer4.py` | Curve builder (current) and the chain tracer it uses |
| `src/train_v3_tail.py`, `src/infer_v3_tail.py` | Model training and inference |
| `src/build_train_v3.py`, `src/build_infer3.py` | Assemble single-file GPU job scripts into `jobs/` |
| `src/rebuild.py`, `src/compact_maps.py`, `src/merge_shards.py` | Re-run the builder on saved maps; compress maps; merge shards |
| `src/evalmaps.py`, `src/oracle.py`, `src/tta_flip.py` | Validation scoring, perfect-mask ceiling test, mirror-averaging test |
| `src/make_figures.py`, `docs/results.csv` | The charts above (Plotly) and the numbers behind them |
| `src/tracer.py`, `src/tracer3.py`, `src/tracer5.py` | Earlier builder versions, kept for comparison |

## Data

ROGII scanned well-log dataset: training scans with annotated curves, plus 1,000 test wells. It is licensed for
non-commercial use, so it is not included here and no scans are shown. The charts show only this system's scores.
