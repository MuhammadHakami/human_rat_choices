"""One stretch of the unseen drive for the film: the photographs, what the sparse cells say in five directions, and what the depth camera says.   notebook-venv python talk/photo_data.py   (after tools/eye_on_photos.py run)
Stretch chosen by rule: the 12 s of the test drive whose share of blocked directions is closest to one third."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "tools")); import eye_on_photos as E
Z, A = np.load(E.CACHE.with_name("pioneer_slam_read.npz")), np.load(E.CACHE); D = R / "talk/build/shot_drive"; D.mkdir(exist_ok=True); [p.unlink() for p in D.glob("*")]; t = Z["t"]; best = min((abs(Z["y"][(t >= a) & (t < a + 12)].mean() - 1 / 3) if ((t >= a) & (t < a + 12)).sum() > 200 else 9, a) for a in np.arange(t.min(), t.max() - 12, .5)); m = (t >= best[1]) & (t < best[1] + 12); fs = list(dict.fromkeys(Z["files"][m])); rows = []
X, near, ta = A["X"].astype(float), A["near"], A["t"]; a = ta <= float(A["end"]) * E.TEACH; g = np.random.default_rng(0); y = near < E.REACH
# the cells that fire, from the run with seed 0, rebuilt exactly
read = E.reader(X[a], y[a], 0, True)
for k, f in enumerate(fs):
    Image.open(E.RAW / str(f)).convert("RGB").save(D / f"{k:03d}.jpg", quality=90); r = [None] * 5
    for i in np.flatnonzero(Z["files"] == f): r[E.OFF.index(int(Z["off"][i]))] = [round(float((Z["z"] < Z["z"][i]).mean()), 3), bool(Z["y"][i])]      # bar: the share of all unseen views it finds less blocked than this one
    rows.append(r)
def right(r): b, o = [q[0] for q in r if q and q[1]], [q[0] for q in r if q and not q[1]]; return (np.mean([x > y_ for x in b for y_ in o]) if b and o else 0, min(len(b), len(o)), max(b or [0]))      # the picture the slide rests on: blocked and open directions side by side, ranked best
rest = max(range(len(rows)), key=lambda k: right(rows[k])); S = json.loads((E.O / "results.json").read_text()); (R / "talk/build/drive.json").write_text(json.dumps(dict(rest=rest, start=float(best[1]), rows=rows, score={n: S[n]["auc"] for n in ("sparse", "linear", "shifted")}, diff=S["sparse_minus_linear"]["auc"], views=S["views"]))); print(len(fs), "photographs from second", best[1], "blocked", round(float(Z["y"][m].mean()), 2), "right at the zero line", round(float(((Z["z"][m] > 0) == Z["y"][m]).mean()), 2))
