"""Downloaded stack の構造を確認する（zarr グループ・ラベル・マスクのパスと shape/dtype）。"""
import zarr, json, sys
from pathlib import Path

base = Path(sys.argv[1] if len(sys.argv) > 1 else "data/hf/stacks/PHerc0139")

def walk(g, prefix=""):
    for k in sorted(g.keys()):
        item = g[k]
        if isinstance(item, zarr.Group):
            yield from walk(item, prefix + k + "/")
        else:
            yield prefix + k, item.shape, str(item.dtype), item.chunks

for seg in sorted(base.iterdir()):
    for pitch in sorted(seg.iterdir()):
        print(f"== {seg.name} / {pitch.name} ==")
        for f in sorted(pitch.iterdir()):
            print("  file:", f.name)
        sz = pitch / "stack.zarr"
        if sz.exists():
            g = zarr.open_group(str(sz), mode="r")
            for name, shape, dt, ch in walk(g):
                print(f"  stack.zarr:{name} shape={shape} dtype={dt} chunks={ch}")
        lab = pitch / "labels"
        if lab.exists():
            for f in sorted(lab.iterdir()):
                print("  label entry:", f.name)
                if f.suffix == ".zarr" or f.is_dir():
                    try:
                        g = zarr.open_group(str(f), mode="r")
                        for name, shape, dt, ch in walk(g):
                            print(f"    {name} shape={shape} dtype={dt} chunks={ch}")
                    except Exception as e:
                        print("    (open failed:", e, ")")
