"""
Side-by-side figure for the held-out segment (w040):
pick the 1024x1024 window with the most labelled ink (from tiles.json),
retrain the raw-profile models on the same train split (fast, sampled),
and render: surface (depth-mean) | ground-truth ink | baseline score |
LR probability. Also renders the learned per-layer weights as a bar chart.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import zarr
from PIL import Image, ImageDraw
from experiment import open_seg, sample_train_pixels, TEST_SEG, NL
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEG_DIR = ROOT / "data" / "hf" / "stacks" / "PHerc0139" / TEST_SEG / "9.362um"
IMG = ROOT / "images"; IMG.mkdir(exist_ok=True)
WIN = 1024

def pick_window():
    tj = json.loads((SEG_DIR / "tiles.json").read_text())
    t = tj["tile"]
    grid = {}
    for e in tj["tiles"]:
        grid[(e["y"] // t, e["x"] // t)] = e["ink"] * e["supervised"]
    H = max(k[0] for k in grid) + 1; W = max(k[1] for k in grid) + 1
    A = np.zeros((H, W))
    for (gy, gx), v in grid.items():
        A[gy, gx] = v
    n = WIN // t
    best, byx = -1, (0, 0)
    for gy in range(0, H - n + 1):
        for gx in range(0, W - n + 1):
            s = A[gy:gy+n, gx:gx+n].sum()
            if s > best:
                best, byx = s, (gy * t, gx * t)
    return byx

def to_img(arr, lo=None, hi=None):
    a = arr.astype(np.float32)
    lo = a.min() if lo is None else lo; hi = a.max() if hi is None else hi
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    return Image.fromarray((a * 255).astype(np.uint8), mode="L").convert("RGB")

def main():
    (y0, x0) = pick_window()
    print(f"window y={y0} x={x0} size={WIN}")
    stack, ink, sup, val = open_seg(TEST_SEG)
    blk = np.asarray(stack[:, y0:y0+WIN, x0:x0+WIN], dtype=np.float32) / 255.0
    lab = np.asarray(ink[y0:y0+WIN, x0:x0+WIN]) > 0
    m = (np.asarray(sup[y0:y0+WIN, x0:x0+WIN]) > 0) & (np.asarray(val[y0:y0+WIN, x0:x0+WIN]) > 0)
    surf = blk.mean(0)
    base = surf.copy()
    print("retraining LR on sampled train pixels (same protocol)...")
    P, y = sample_train_pixels()
    scaler = StandardScaler().fit(P)
    lr = LogisticRegression(max_iter=1000).fit(scaler.transform(P), y)
    Pw = np.moveaxis(blk, 0, -1).reshape(-1, NL)
    prob = lr.predict_proba(scaler.transform(Pw))[:, 1].reshape(WIN, WIN)

    panels = [("Surface (depth mean)", to_img(surf)),
              ("Ground-truth ink label", to_img(lab.astype(np.float32), 0, 1)),
              ("Baseline: mean + threshold", to_img(base)),
              ("Learned layer weights (LR)", to_img(prob, 0, 1))]
    S = 512; strip = 28
    canvas = Image.new("RGB", (S * 4, S + strip), "white")
    d = ImageDraw.Draw(canvas)
    for i, (title, im) in enumerate(panels):
        canvas.paste(im.resize((S, S)), (i * S, strip))
        d.text((i * S + 8, 8), title, fill="black")
    canvas.save(IMG / "side_by_side.png")
    print("saved images/side_by_side.png")

    # per-layer weights bar chart
    w = lr.coef_[0]
    Wc, Hc, mid = 840, 300, 150
    chart = Image.new("RGB", (Wc, Hc), "white")
    d = ImageDraw.Draw(chart)
    scale = (Hc / 2 - 20) / np.abs(w).max()
    d.line([(30, mid), (Wc - 10, mid)], fill="black")
    bw = (Wc - 50) / NL
    for i, v in enumerate(w):
        x = 35 + i * bw
        y = mid - v * scale
        d.rectangle([x, min(y, mid), x + bw - 2, max(y, mid)], fill=(60, 60, 60))
    d.text((35, 6), "Logistic-regression weight per depth layer (0 = top of stack)", fill="black")
    chart.save(IMG / "layer_weights.png")
    print("saved images/layer_weights.png")

if __name__ == "__main__":
    main()
