# Wellbore curve tracing: turning scanned well logs back into data

Oil and gas companies hold decades of well logs that exist only as scanned paper: very long, narrow images with several
measurement curves drawn over a grid, labels and each other. This project reads those scans and turns every curve back
into a list of (x, y) points that software can use.

**Result:** on 1,000 unseen wells the system scores **0.714 Curve-PQ** (a 0 to 1 score explained below), up from 0.40 for
the first version. On 30 held-out validation wells it scores 0.76.

## The problem in plain words

- Each well is one TIFF, about 1,500 px wide and up to 150,000 px tall.
- A scan holds up to ~20 curves, solid, dashed or dotted, in different colours, crossing each other and the grid.
- The output is one polyline per curve. A gap inside a curve is allowed (marked with `null`).

**How it is scored (Curve-PQ).** The image is cut into 1,600-row windows. In each window, every predicted curve is paired
one-to-one with a true curve. A pair counts only if their points agree within 4 px (F-score of at least 0.5). Missed
curves and invented curves both cost points, and merging two crossing curves into one is penalised. Window scores are
averaged per well, then over wells.

## How it works

```
scan (TIFF) ──> U-Net ──> per pixel: "is this a curve?" + 4-number "which curve" code ──> curve builder ──> polylines
```

1. **Pixel model** (`src/train_v3_tail.py`). A U-Net with a pretrained ResNet34 encoder (24M parameters), trained on
   2,750 wells. For every pixel it outputs two things:
   - the probability that the pixel is on a curve;
   - a 4-number "identity" code, trained with a discriminative loss so that pixels of the same curve get nearby codes
     and different curves get distant ones.

   Training uses random scale and colour changes and mirrored copies. The images are far too tall for a GPU, so it
   works on overlapping 1,024 px tiles.
2. **Curve builder** (`src/tracer6.py`, using `src/tracer4.py`). This is the part that matters most.
   - Keep pixels with probability above 0.8.
   - In each 1,600-row window, group pixels by their identity code with a fast binned mean shift (`BW` is its width).
   - Trace each group into a thin chain.
   - Drop pieces shorter than 1,500 px.
   - Pack pieces from different windows into shared output curves.
3. **Mirror averaging.** The model also runs on the left-right mirrored image, and the two probability maps are
   averaged before building.
4. **Fast iteration loop** (`src/rebuild.py`, `src/compact_maps.py`). Model outputs are saved as compact maps, 17x
   smaller with no loss of score. New builder settings can then be tried in minutes without re-running the GPU model.

GPU work ran as Kaggle notebooks (`jobs/`, built from `src/` by `src/build_train_v3.py` and `src/build_infer3.py`),
split into 2 parallel shards. Everything else runs on a laptop CPU.

## How it improved

| Version | Change | Unseen wells (1,000) |
|---|---|---|
| 1 | Plain U-Net mask + skeleton tracer that cuts curves at junctions and re-joins them by direction and colour | 0.40 |
| 2 | Identity code per pixel, so crossing curves can be told apart | 0.55 |
| 3 | Pretrained encoder, 2,750 training wells, builder works window by window | 0.68 |
| 3.2 | Stricter builder: probability > 0.8, drop pieces under 1,500 px | 0.69 |
| 3.5 | Mirror averaging on all wells | 0.713 |
| 3.7 | Clustering width tuned (BW 1.35) | **0.714** |

## What I learned

- **The builder was the bottleneck, not the model.** Even perfect pixel masks score only ~0.5 with a naive builder.
  Most of the gains came from how pixels become curves.
- **Small validation sets mislead.** On the 30 validation wells, clustering width 1.2 looked best (0.768 vs 0.761).
  On 1,000 unseen wells, 1.35 was best and 1.2 was worse.
- **Same code, different library versions, different output.** The same builder run on my PC and in the cloud
  agreed on only ~88% of points, because of OpenCV versions. Re-running in the cloud reproduced the cloud results
  exactly (24 of 24 wells), which made comparisons trustworthy again.
- **Bigger is not automatically better.** A ResNet50 version trained on twice the wells, within the same time budget,
  validated worse (0.568 vs 0.592).

## Layout

| Path | What |
|---|---|
| `src/tracer6.py`, `src/tracer4.py` | Curve builder (current) and the chain tracer it uses |
| `src/tracer.py`, `src/tracer3.py`, `src/tracer5.py` | Earlier builder versions |
| `src/train_v3_tail.py`, `src/infer_v3_tail.py` | Training and inference code for the GPU jobs |
| `src/build_train_v3.py`, `src/build_infer3.py` | Assemble those into single job scripts under `jobs/` |
| `src/rebuild.py`, `src/compact_maps.py`, `src/merge_shards.py` | Re-run the builder on saved maps; shrink maps; merge shards |
| `src/evalmaps.py`, `src/oracle.py`, `src/tta_flip.py` | Validation scoring, perfect-mask tests, mirror averaging test |
| `src/viz*.py`, `src/breakdown*.py`, `src/diag.py` | Plots and error breakdowns |
| `jobs/train`, `jobs/infer`, `jobs/rebuild` | The GPU/CPU job scripts as run |

## Data

ROGII scanned well-log dataset (training images, masks and annotated curves; 1,000 test wells). Non-commercial use;
not included in this repository.

*Write-up 2026-12-20, prepared with Claude Opus 5.5.*
