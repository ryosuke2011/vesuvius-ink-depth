"""
Variant: per-stack layer standardization before aggregation.
For each stack independently, per-layer mean/std are computed from that
stack's own valid pixels (unsupervised - no labels used), and every pixel
profile is standardized with them. Same split / models / protocol as
experiment.py. Question: does removing per-stack intensity shift fix the
cross-segment threshold transfer?
"""
import json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import (open_seg, feats_from_profiles, best_f1_threshold,
                        TRAIN_SEGS, TEST_SEG, NL, TILE, OUT, rng)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, average_precision_score

def layer_stats(seg, max_tiles=40):
    stack, ink, sup, val = open_seg(seg)
    H, W = ink.shape
    tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    rng.shuffle(tiles)
    s = np.zeros(NL); s2 = np.zeros(NL); n = 0
    for (y, x) in tiles[:max_tiles]:
        m = np.asarray(val[y:y+TILE, x:x+TILE]) > 0
        if not m.any():
            continue
        blk = np.asarray(stack[:, y:y+TILE, x:x+TILE], dtype=np.float64)
        P = np.moveaxis(blk, 0, -1).reshape(-1, NL)[m.reshape(-1)]
        s += P.sum(0); s2 += (P ** 2).sum(0); n += len(P)
    mu = s / n; sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1.0))
    return mu.astype(np.float32), sd.astype(np.float32)

def std_profiles(blk_u8, mu, sd):
    P = np.moveaxis(blk_u8.astype(np.float32), 0, -1).reshape(-1, NL)
    return (P - mu) / sd

def sample_train(per_seg=20000):
    profs, ys = [], []
    stats = {}
    for seg in TRAIN_SEGS:
        mu, sd = layer_stats(seg); stats[seg] = (mu, sd)
        stack, ink, sup, val = open_seg(seg)
        H, W = ink.shape
        got_p = got_n = 0
        tiles = [(y, x) for y in range(0, H, TILE) for x in range(0, W, TILE)]
        rng.shuffle(tiles)
        for (y, x) in tiles:
            if got_p >= per_seg and got_n >= per_seg:
                break
            blk = np.asarray(stack[:, y:y+TILE, x:x+TILE])
            m = (np.asarray(sup[y:y+TILE, x:x+TILE]) > 0) & (np.asarray(val[y:y+TILE, x:x+TILE]) > 0)
            lab = np.asarray(ink[y:y+TILE, x:x+TILE]) > 0
            P = std_profiles(blk, mu, sd)
            m1 = m.reshape(-1); l1 = lab.reshape(-1)
            for want, cap, got in ((True, per_seg, got_p), (False, per_seg, got_n)):
                idx = np.flatnonzero(m1 & (l1 == want))
                take = min(cap - got, len(idx))
                if take <= 0 or len(idx) == 0:
                    continue
                sel = rng.choice(idx, size=take, replace=False)
                profs.append(P[sel]); ys.append(np.full(take, int(want), dtype=np.int8))
                if want: got_p += take
                else: got_n += take
        print(f"  sampled {seg}: pos={got_p} neg={got_n}", flush=True)
    return np.concatenate(profs), np.concatenate(ys), stats

def collect(seg, mu, sd, lr, gbt):
    stack, ink, sup, val = open_seg(seg)
    H, W = ink.shape
    store = {k: [] for k in ("base_std", "lr_std", "gbt_std")}
    labels = []
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            m = (np.asarray(sup[y:y+TILE, x:x+TILE]) > 0) & (np.asarray(val[y:y+TILE, x:x+TILE]) > 0)
            if not m.any():
                continue
            blk = np.asarray(stack[:, y:y+TILE, x:x+TILE])
            Pm = std_profiles(blk, mu, sd)[m.reshape(-1)]
            store["base_std"].append(Pm.mean(1))
            store["lr_std"].append(lr.predict_proba(Pm)[:, 1])
            store["gbt_std"].append(gbt.predict_proba(feats_from_profiles(Pm))[:, 1])
            labels.append((np.asarray(ink[y:y+TILE, x:x+TILE]) > 0)[m])
    return {k: np.concatenate(v) for k, v in store.items()}, np.concatenate(labels)

def main():
    t0 = time.time()
    print("sampling (standardized)...", flush=True)
    P, y, _ = sample_train()
    print(f"train samples: {len(y)}", flush=True)
    thr_b, _ = best_f1_threshold(P.mean(1), y)
    lr = LogisticRegression(max_iter=1000).fit(P, y)
    thr_l, _ = best_f1_threshold(lr.predict_proba(P)[:, 1], y)
    F = feats_from_profiles(P)
    gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=42).fit(F, y)
    thr_g, _ = best_f1_threshold(gbt.predict_proba(F)[:, 1], y)
    print(f"train-tuned thresholds: base={thr_b:.4f} lr={thr_l:.4f} gbt={thr_g:.4f}", flush=True)
    mu, sd = layer_stats(TEST_SEG)
    scores, ytest = collect(TEST_SEG, mu, sd, lr, gbt)
    thrs = {"base_std": thr_b, "lr_std": thr_l, "gbt_std": thr_g}
    res = {"protocol": "per-stack layer standardization, same split as experiment.py",
           "thresholds_from_train": thrs, "models": {}}
    for name, sc in scores.items():
        f1 = float(f1_score(ytest, sc >= thrs[name]))
        ap = float(average_precision_score(ytest, sc))
        thr_o, f1_o = best_f1_threshold(sc, ytest)
        res["models"][name] = {"f1_at_train_threshold": f1, "average_precision": ap,
                               "oracle_best_f1_on_test": f1_o, "oracle_threshold": thr_o}
        print(f"{name}: F1@train-thr={f1:.4f}  AP={ap:.4f}  (oracle F1={f1_o:.4f} @ {thr_o:.3f})", flush=True)
        np.save(OUT / f"scores_{name}.npy", sc.astype(np.float32))
    res["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "metrics_norm.json").write_text(json.dumps(res, indent=2))
    print("saved results/metrics_norm.json")

if __name__ == "__main__":
    main()
