"""The purple pair behind the poster and the page: the fly's brain, one dot for each of its neurons (positions of the FlyWire v783 release, Schlegel et al. 2024), and the fly's body (NeuroMechFly) from above.
python tools/build_haze.py   (notebook-venv; reads the embodiome repository)   -> site/data/haze/{brain,fly,wings}.png as white with transparency, kc.json; poster/build/haze_{brain,fly}.png in purple at print size"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
R = Path(__file__).resolve().parents[1]; E = Path.home() / "Documents/papers/embodiome"; W = R / "site/data/haze"; W.mkdir(exist_ok=True); B = R / "poster/build"; PUR = (125, 60, 152)
D = pd.read_csv(E / "data/real_sources/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False, usecols=["pos_x", "pos_y", "cell_type"]); kc = D.cell_type.astype(str).str.startswith("KC").to_numpy(); P = D[["pos_x", "pos_y"]].to_numpy(float); lo, hi = np.nanpercentile(P, .05, axis=0), np.nanpercentile(P, 99.95, axis=0); X = (P - (lo + hi) / 2) / (hi[0] - lo[0]) * 2; ok = np.isfinite(X).all(1) & (np.abs(X[:, 0]) < 1.03) & (np.abs(X[:, 1]) < .53)
def layer(m, w, h, dot, top):                                                     # dots added up, squeezed so that dense places do not burn out
    a = np.zeros((h, w)); x = ((X[m, 0] / 1.04 + 1) / 2 * (w - 1)).astype(int); y = ((X[m, 1] / .54 + 1) / 2 * (h - 1)).astype(int); np.add.at(a, (y, x), 1.); a = gaussian_filter(a, dot) * 2 * np.pi * dot ** 2; return np.clip(1 - np.exp(-a * top), 0, 1)
def fly(size, scale=.96):
    r = E / "data/audit/fly_arc_tu93_strict_20261224/rec/1_fearoff_0"; m, p, z = (np.load(r / f"{n}.npz") for n in ("fly_mesh", "fly_pose", "rec")); k = 194; Xp, M = p["xpos"][k], p["xmat"][k].reshape(-1, 3, 3); hd = np.pi / 2 - float(z["hd"][z["frame"][k]]); rot = np.array([[np.cos(hd), -np.sin(hd)], [np.sin(hd), np.cos(hd)]]); S = size * 3; T = []
    for j, i in enumerate(m["ids"]): T.append(((m[f"v{i}"] @ M[j].T + Xp[j])[:, :2] @ rot.T, m[f"f{i}"], str(m[f"n{i}"]).lower()))
    A = np.concatenate([v for v, _, _ in T]); c = (A.min(0) + A.max(0)) / 2; s = S * scale / 2 / np.abs(A - c).max(); out = []
    for wing in (False, True):
        im = Image.new("L", (S, S)); d = ImageDraw.Draw(im)
        for v, f, n in T:
            if ("wing" in n) != wing: continue
            q = np.c_[S / 2 + (v[:, 0] - c[0]) * s, S / 2 - (v[:, 1] - c[1]) * s]; w = max(1, int(S * .006)) if any(t in n for t in ("femur", "tibia", "tarsus")) else 0
            for t in f: d.polygon([tuple(q[u]) for u in t], fill=255, outline=255 if w else None, width=max(1, w))
        out.append(np.asarray(im.resize((size, size), Image.LANCZOS), float) / 255)
    return out
def save(a, p, rgb=(255, 255, 255)): Image.fromarray(np.dstack([*(np.full(a.shape, v, np.uint8) for v in rgb), (np.clip(a, 0, 1) * 255).astype(np.uint8)])).save(p, optimize=True)
g = np.random.default_rng(0); save(np.maximum(layer(ok & ~kc, 720, 374, .8, .42) * .8, layer(ok & kc, 720, 374, .9, .6)), W / "brain.png"); K = X[g.choice(np.flatnonzero(ok & kc), 260, False)]; (W / "kc.json").write_text(json.dumps(np.round(np.c_[K[:, 0] / 1.04, K[:, 1] / 1.04], 3).ravel().tolist(), separators=(",", ":"))); b, w = fly(300); save(b, W / "fly.png"); save(w, W / "wings.png")
save(np.clip(layer(ok & ~kc, 3000, 1558, 2.0, .55) * .72 + layer(ok & kc, 3000, 1558, 3.2, .9) * .9, 0, 1), B / "haze_brain.png", PUR); a_, k_ = layer(ok & ~kc, 2000, 1038, 1.4, .5), layer(ok & kc, 2000, 1038, 2.4, .9); mix = np.clip(k_ / np.maximum(a_ + k_, 1e-6), 0, 1)[..., None]; Image.fromarray(np.dstack([(np.array([158, 104, 214]) * (1 - mix) + np.array([240, 214, 255]) * mix).astype(np.uint8), (np.clip(a_ * .85 + k_, 0, 1) * 255).astype(np.uint8)])).save(B / "haze_brain_dark.png")      # for the dark panel, the Kenyon cells lit
b, w = fly(1500); save(np.maximum(b, w * .42), B / "haze_fly.png", PUR); print(int(ok.sum()), "neurons,", int((ok & kc).sum()), "Kenyon cells;", {f.name: f.stat().st_size for f in W.iterdir()})
