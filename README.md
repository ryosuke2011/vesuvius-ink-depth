# vesuvius-ink-depth

**Does learned depth aggregation beat the mean? A reproducible comparison — with a negative result — on Vesuvius Challenge surface stacks.**

Ink detection on Vesuvius surface stacks starts from a stack of CT samples taken
along the surface normal (here: 28 layers at 9.362 µm pitch). The standard,
simple aggregation is the **depth mean**. This project asks whether *learning*
how to aggregate the depth profile — per-layer weights, or depth-profile
features with gradient boosting — improves ink detection on a **fully held-out
segment**, and whether the decision threshold tuned on training segments
transfers. All numbers below are measured, on the protocol described here.

## Result (held-out segment, 1,629,734 supervised pixels, ink fraction 0.440)

| Model | F1 @ train-tuned threshold | Average precision | Oracle F1 on test (reference only) |
|---|---|---|---|
| **Baseline: depth mean + threshold** | **0.6107** | 0.4079 | 0.6109 |
| Logistic regression on 28 layer values (learned layer weights) | 0.6079 | **0.4595** | 0.6109 |
| Gradient boosting on 12 depth-profile features | 0.5311 | 0.4488 | 0.6109 |
| Depth mean after per-stack layer standardization | 0.6109 | 0.4076 | 0.6109 |
| LR after per-stack layer standardization | 0.6109 | 0.4543 | 0.6109 |
| GBT after per-stack layer standardization | 0.5485 | 0.4365 | 0.6113 |

## Findings

1. **Learned depth aggregation does not beat the depth mean in F1 on a held-out
   segment.** Every variant's best achievable F1 on the held-out segment is the
   same ≈ 0.611 — the ceiling appears to be set by the label/signal
   characteristics of this data, not by the aggregation rule.
2. **Ranking does improve.** Learned layer weights raise average precision from
   0.408 to 0.460 (+0.052), and the learned weights alternate in sign across
   depth (see `images/layer_weights.png`) — the model exploits contrast
   *between* layers rather than overall brightness. This helps ranking and
   visualization, but not thresholded F1.
3. **Threshold transfer across segments is the weak point.** Gradient boosting
   looked much better on training segments (F1 0.77 on train samples) than on
   the held-out segment (0.53 at the transferred threshold). Per-stack layer
   standardization (unsupervised; each stack standardized by its own valid-pixel
   statistics) closed the calibration gap for logistic regression — its
   train-tuned threshold (0.242) matched its held-out optimum (0.239) — but did
   not raise F1 above the baseline.

We report this as-is: a small, fully reproducible negative result with a
calibration analysis, intended to save others the same experiment and to give
a clean baseline harness for this dataset.

![Side-by-side: surface, ground-truth label, baseline score, learned-weights probability](images/side_by_side.png)

## Data

- Source: HuggingFace dataset
  [`nestorvfx/vesuvius-ink-training`](https://huggingface.co/datasets/nestorvfx/vesuvius-ink-training)
  (surface stacks + official ink labels; **CC BY-NC 4.0**; derived from Vesuvius
  Challenge open data — Angelotti et al., *Vesuvius Challenge - CT Scans of
  Herculaneum Papyri*). Data is **not** redistributed in this repository.
- Used subset: scroll **PHerc0139**, 9.362 µm stacks (28 layers):
  - Train segments: `20260108000000-w041_2026010816`, `20260302000000-w039_2026030210`,
    `20260115000000-w044_2026011522`, `20260317000000-w035_2026031718`
  - Held-out test segment: `20250831000000-w040_2025083102` (never used for
    training or threshold tuning)
- Metrics are computed only over pixels inside both the supervision mask and
  the valid mask.

## Protocol

- Segment-level split (no pixel from the test segment is seen in training).
- Training uses balanced pixel sampling (160,000 pixels; 20k positive + 20k
  negative per train segment), seed 42.
- Each model's threshold is tuned **on training samples only** and then applied
  unchanged to the held-out segment. "Oracle F1" (threshold tuned on the test
  segment itself) is reported only as a reference ceiling.
- Everything runs on CPU; stacks are processed in 512×512 tiles and never fully
  loaded into memory.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# download the five stacks used here (~0.72 GB total)
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
segs = ["20260108000000-w041_2026010816", "20260302000000-w039_2026030210",
        "20260115000000-w044_2026011522", "20260317000000-w035_2026031718",
        "20250831000000-w040_2025083102"]
snapshot_download(repo_id="nestorvfx/vesuvius-ink-training", repo_type="dataset",
                  local_dir="data/hf",
                  allow_patterns=[f"stacks/PHerc0139/{s}/9.362um/**" for s in segs])
PY

.venv/bin/python code/experiment.py        # -> results/metrics.json
.venv/bin/python code/experiment_norm.py   # -> results/metrics_norm.json
.venv/bin/python code/make_figure.py       # -> images/side_by_side.png, images/layer_weights.png
```

## Limitations

- One scroll (PHerc0139) and one pitch (9.362 µm); the held-out unit is a
  segment, not a whole scroll (the dataset's own splits are stricter).
- Pixel-wise models only — no spatial context, no CNNs. Spatial models may
  behave differently; this study isolates the *depth aggregation* question.
- The ink labels are the dataset's official labels; label noise/dilation likely
  contributes to the observed F1 ceiling.

## License

Code: MIT (see `LICENSE`). Data: CC BY-NC 4.0, held by its creators; not
included here. If you use the data, cite the Vesuvius Challenge dataset as
specified on its dataset page.
