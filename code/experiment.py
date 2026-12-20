"""
Depth-aggregation experiment for Vesuvius surface-stack ink detection.

Data: HF dataset nestorvfx/vesuvius-ink-training (CC BY-NC 4.0), PHerc0139
segments at 9.362 um pitch. Each stack is (28, H, W) uint8 sampled along the
surface normal, with 2D ink labels + supervision/valid masks.

Split (segment-level, no pixel leakage):
  train: w041, w039, w044, w035
  held-out test: w040 (never touched during training / threshold tuning)

Models compared on held-out w040 (metrics over supervision & valid pixels):
  A baseline_mean : score = mean of all 28 layers, threshold tuned on train
  B lr_layers     : logistic regression on the 28 raw layer intensities
                    (= learned per-layer weights)
  C gbt_features  : HistGradientBoosting on engineered depth-profile features
"""
import json, time
from pathlib import Path
import numpy as np
import zarr
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "hf" / "stacks" / "PHerc0139"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
TILE = 512
SEED = 42
rng = np.random.default_rng(SEED)

TRAIN_SEGS = ["20260108000000-w041_2026010816", "20260302000000-w039_2026030210",
              "20260115000000-w044_2026011522", "20260317000000-w035_2026031718"]
TEST_SEG = "20250831000000-w040_2025083102"
NL = 28

def open_seg(seg):
    p = DATA / seg / "9.362um"
    return (zarr.open_array(str(p / "stack.zarr"), mode="r"),
            zarr.open_array(str(p / "labels" / "ink.zarr"), mode="r"),
            zarr.open_array(str(p / "labels" / "supervision.zarr"), mode="r"),
            zarr.open_array(str(p / "labels" / "valid.zarr"), mode="r"))

def feats_from_profiles(P):
    """P: (N, 28) float32 in [0,1] -> engineered depth-profile features (N, 12)."""
    mean = P.mean(1); mx = P.max(1); mn = P.min(1); sd = P.std(1)
    top = P[:, :7].mean(1); mid = P[:, 10:18].mean(1); bot = P[:, 21:].mean(1)
    argmax = P.argmax(1) / (NL - 1)
    slope = P[:, 14:].mean(1) - P[:, :14].mean(1)
    return np.column_stack([mean, mx, mn, sd, top, mid, bot, argmax, slope,
                            mx - mean, mid - top, mid - bot]).astype(np.float32)

FEATURE_NAMES = ["mean", "max", "min", "std", "top7_mean", "mid8_mean", "bot7_mean",
                 "argmax_norm", "slope", "max_minus_mean", "mid_minus_top", "mid_minus_bot"]

def sample_train_pixels(per_seg_pos=20000, per_seg_neg=20000):
    """Balanced pixel sampling from train segments. Returns profiles (N,28), y (N,)."""
    profs, ys = [], []
    for seg in TRAIN_SEGS:
        stack, ink, sup, val = open_seg(seg)
        H, W = ink.shape
        got_p = got_n = 0
        tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
        rng.shuffle(tiles)
        for (y, x) in tiles:
            if got_p >= per_seg_pos and got_n >= per_seg_neg:
                break
            blk = np.asarray(stack[:, y:y+TILE, x:x+TILE], dtype=np.float32) / 255.0
            m = (np.asarray(sup[y:y+TILE, x:x+TILE]) > 0) & (np.asarray(val[y:y+TILE, x:x+TILE]) > 0)
            lab = np.asarray(ink[y:y+TILE, x:x+TILE]) > 0
            P = np.moveaxis(blk, 0, -1).reshape(-1, NL)
            m1 = m.reshape(-1); l1 = lab.reshape(-1)
            for want, cap, got in ((True, per_seg_pos, got_p), (False, per_seg_neg, got_n)):
                idx = np.flatnonzero(m1 & (l1 == want))
                if len(idx) == 0:
                    continue
                take = min(cap - got, len(idx))
                if take <= 0:
                    continue
                sel = rng.choice(idx, size=take, replace=False)
                profs.append(P[sel]); ys.append(np.full(take, int(want), dtype=np.int8))
                if want: got_p += take
                else: got_n += take
        print(f"  sampled {seg}: pos={got_p} neg={got_n}", flush=True)
    return np.concatenate(profs), np.concatenate(ys)

def best_f1_threshold(scores, y):
    order = np.argsort(-scores)
    ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    P = ys.sum()
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(P, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    return float(scores[order][i]), float(f1[i])

def collect_scores(seg, models):
    """Full-segment scoring in tiles; returns dict of score arrays + labels
    restricted to supervision & valid pixels."""
    stack, ink, sup, val = open_seg(seg)
    H, W = ink.shape
    store = {k: [] for k in ("baseline_mean", "lr_layers", "gbt_features")}
    labels = []
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            m = (np.asarray(sup[y:y+TILE, x:x+TILE]) > 0) & (np.asarray(val[y:y+TILE, x:x+TILE]) > 0)
            if not m.any():
                continue
            blk = np.asarray(stack[:, y:y+TILE, x:x+TILE], dtype=np.float32) / 255.0
            P = np.moveaxis(blk, 0, -1).reshape(-1, NL)
            Pm = P[m.reshape(-1)]
            store["baseline_mean"].append(Pm.mean(1))
            store["lr_layers"].append(models["lr"].predict_proba(models["scaler"].transform(Pm))[:, 1])
            store["gbt_features"].append(models["gbt"].predict_proba(feats_from_profiles(Pm))[:, 1])
            labels.append((np.asarray(ink[y:y+TILE, x:x+TILE]) > 0)[m])
    return {k: np.concatenate(v) for k, v in store.items()}, np.concatenate(labels)

def main():
    t0 = time.time()
    print("sampling train pixels...", flush=True)
    P, y = sample_train_pixels()
    print(f"train samples: {len(y)} (pos={int(y.sum())})", flush=True)

    # Baseline threshold from train sample scores
    base_scores = P.mean(1)
    thr_base, f1_base_tr = best_f1_threshold(base_scores, y)
    print(f"baseline train-tuned threshold={thr_base:.4f} (train-sample F1={f1_base_tr:.4f})")

    scaler = StandardScaler().fit(P)
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(P), y)
    print("lr trained; per-layer weights:", np.round(lr.coef_[0], 3).tolist())
    lr_scores = lr.predict_proba(scaler.transform(P))[:, 1]
    thr_lr, f1_lr_tr = best_f1_threshold(lr_scores, y)
    print(f"lr train-tuned threshold={thr_lr:.4f} (train-sample F1={f1_lr_tr:.4f})")

    F = feats_from_profiles(P)
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_depth=None, random_state=SEED).fit(F, y)
    gbt_scores = gbt.predict_proba(F)[:, 1]
    thr_gbt, f1_gbt_tr = best_f1_threshold(gbt_scores, y)
    print(f"gbt train-tuned threshold={thr_gbt:.4f} (train-sample F1={f1_gbt_tr:.4f})")

    models = {"lr": lr, "scaler": scaler, "gbt": gbt}
    thresholds = {"baseline_mean": thr_base, "lr_layers": thr_lr, "gbt_features": thr_gbt}

    print(f"scoring held-out segment {TEST_SEG} ...", flush=True)
    scores, ytest = collect_scores(TEST_SEG, models)
    print(f"held-out supervised pixels: {len(ytest)} (ink={int(ytest.sum())}, "
          f"ink fraction={ytest.mean():.4f})", flush=True)

    results = {"test_segment": TEST_SEG, "train_segments": TRAIN_SEGS,
               "n_test_pixels": int(len(ytest)), "test_ink_fraction": float(ytest.mean()),
               "thresholds_from_train": thresholds, "models": {}}
    for name, sc in scores.items():
        f1 = float(f1_score(ytest, sc >= thresholds[name]))
        ap = float(average_precision_score(ytest, sc))
        thr_o, f1_o = best_f1_threshold(sc, ytest)
        results["models"][name] = {"f1_at_train_threshold": f1, "average_precision": ap,
                                   "oracle_best_f1_on_test": f1_o, "oracle_threshold": thr_o}
        print(f"{name}: F1@train-thr={f1:.4f}  AP={ap:.4f}  (oracle F1={f1_o:.4f} @ {thr_o:.3f})", flush=True)
        np.save(OUT / f"scores_{name}.npy", sc.astype(np.float32))
    np.save(OUT / "labels_test.npy", ytest)
    results["lr_layer_weights"] = lr.coef_[0].tolist()
    results["lr_intercept"] = float(lr.intercept_[0])
    results["feature_names"] = FEATURE_NAMES
    results["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print("saved results/metrics.json")

if __name__ == "__main__":
    main()
